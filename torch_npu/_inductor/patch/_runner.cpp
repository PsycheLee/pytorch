#include <iostream>
#include <vector>

#include "torch/script.h"

#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_npu.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include "torch_npu/csrc/core/npu/register/OptionRegister.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"

#include <torch_npu/torch_npu.h>
#include <acl/acl.h>

#include <fstream>
#include <string>
#include <cctype>
#include <chrono>

void removeWhitespace(std::string& str) {
    std::string result;
    for (char c : str) {
        if (!std::isspace(c)) {
            result += c;
        }
    }
    str = result;
}

int extractValue(const std::string& json_str, const std::string& key) {
    std::string target_key = "\"" + key + "\":";  // "input_ids":
    size_t pos = json_str.find(target_key);
    
    if (pos == std::string::npos) {
        std::cerr << "Key '" << target_key << "' not found!" << std::endl;
        return -1;
    }
    
    pos += target_key.length();
    size_t end = json_str.find_first_not_of("0123456789", pos);
    return std::stoi(json_str.substr(pos, end - pos));
}

std::string parseArgMapJson(const std::string &argMapPath){
    std::ifstream jsonfile(argMapPath); 
    if (!jsonfile.is_open()) {
        std::cerr << "Failed to open file!" << std::endl;
        return nullptr;
    }
    std::string json_str{
        std::istreambuf_iterator<char>(jsonfile),
        std::istreambuf_iterator<char>()
    };
    removeWhitespace(json_str);
    return json_str;
}

void loadDebertaWeights(std::vector<torch::Tensor> &inputs, std::string weightArgPath, int num){
    if(inputs.size()==num)return;
    inputs.reserve(num);
    torch::jit::script::Module weightTensors = torch::jit::load(weightArgPath);
    //FIXME
    for(int i=0;i<num;i++){
        std::string argName = "arg_" + std::to_string(i);
        inputs.push_back(weightTensors.attr(argName).toTensor());
    }
}

const std::map<std::string,std::string> getDebertaFilepathFromBatch(int batchSize){
    std::map<std::string,std::string> ret;
    // "/host/zcl/deberta_aoti/deberta_new.pt2",
    // "/host/zcl/weights/args_aoti.pt",
    // "/host/zcl/weights/input_args_map_aoti.json"
    std::string batchString = std::to_string(batchSize);
    std::string basePath = "/host/deberta_files/batch_" + batchString;

    ret["pt2Path"] = basePath + "/deberta_" + batchString + ".pt2";
    ret["weightArgPath"] = basePath + "/data/aotinductor/model/weight_args_" + batchString + ".pt";
    ret["argMapPath"] = basePath + "/data/aotinductor/model/args_map_" + batchString +  ".json";
    return ret;
}

std::vector<torch::Tensor> runDebertaModelInference(
    const std::map<std::string,torch::Tensor> &userInputs, const int batchSize){

    const auto paths = getDebertaFilepathFromBatch(batchSize);
    const std::string pt2Path = paths.at("pt2Path");
    const std::string weightArgPath = paths.at("weightArgPath");
    const std::string argMapPath = paths.at("argMapPath");
    
    std::cerr<<"pt path : "<<pt2Path<<std::endl;
    std::cerr<<"weightArgPath : "<<weightArgPath<<std::endl;
    std::cerr<<"argMapPath : "<<argMapPath<<std::endl;

    // std::string json_str = parseArgMapJson(argMapPath);

    std::vector<torch::Tensor> inputs(4);

    // loadDebertaWeights(inputs, weightArgPath, extractValue(json_str, "input_arg_length"));
    //FIXME
    // inputs[extractValue(json_str, "input_ids")] = userInputs.at("input_ids");
    // inputs[extractValue(json_str, "segment_ids")] = userInputs.at("segment_ids");
    // inputs[extractValue(json_str, "input_mask")] = userInputs.at("input_mask");

    inputs[0] = userInputs.at("input_ids");
    inputs[1] = userInputs.at("segment_ids");
    inputs[2] = userInputs.at("input_mask");
    inputs[3] = userInputs.at("batching_index");

    torch::inductor::AOTIModelPackageLoader loader(pt2Path);
    torch::inductor::AOTIModelContainerRunner* runner = loader.get_runner();
    std::vector<torch::Tensor> outputs = runner->run(inputs);
    

    // aclError error_flag = c10_npu::npuSynchronizeDevice();
    // if(error_flag!=ACL_SUCCESS){
    //     std::cout<<"fxxk 0"<<std::endl;
    //     throw std::runtime_error(std::to_string(error_flag));
    // }


    return outputs;
}

int main() {
    c10::InferenceMode mode;
    torch::inductor::RegistNpu();

    // Status QSEngineInterfaceInherit::Infer(QSIOTensor& in, QSIOTensor& out, void* stream)
    //QSIOTensor -> userInputs
    c10_npu::option::SetOption("ALLOW_INTERNAL_FORMAT","disable");

    torch::jit::script::Module tensors = torch::jit::load("/host/deberta_files/inputs/deberta_inputs_1.pth");

    // tensors.to(at::kPrivateUse1);
    torch::Tensor input_ids = tensors.attr("input_ids").toTensor().to(at::kPrivateUse1);
    torch::Tensor segment_ids = tensors.attr("segment_ids").toTensor().to(at::kPrivateUse1);
    torch::Tensor input_mask = tensors.attr("input_mask").toTensor().to(at::kPrivateUse1);
    torch::Tensor batching_index = tensors.attr("batching_index").toTensor().to(at::kPrivateUse1);

    // std::cout<<input_ids<<std::endl;
    // std::cout<<segment_ids<<std::endl;
    // std::cout<<input_mask<<std::endl;
    // std::cout<<batching_index<<std::endl;

    int batchSize = input_ids.size(0) - 1;

    std::map<std::string,torch::Tensor> userInputs={
        {"input_ids", input_ids},
        {"segment_ids", segment_ids},
        {"input_mask", input_mask},
        {"batching_index", batching_index}
    };

    std::vector<torch::Tensor> outputs = runDebertaModelInference(userInputs, batchSize);

    // aclError error_flag = c10_npu::npuSynchronizeDevice();
    // if(error_flag!=ACL_SUCCESS){
    //     std::cout<<"fxxk"<<std::endl;
    //     throw std::runtime_error(std::to_string(error_flag));
    // }

    for(auto &out: outputs)out = out.to(torch::kCPU);
    torch_npu::finalize_npu();

    std::cout << outputs[0] << std::endl;
    std::cout << outputs[1] << std::endl;
    return 0;
}