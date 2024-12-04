#pragma once
#ifndef PYTORCH_DATAMODEL_H
#define PYTORCH_DATAMODEL_H
namespace torch_npu{
namespace profiler{
namespace dyno{
struct DataModel {
    bool valid;
    int a;
    int b;
    DataModel(bool valid = false, int a = 0, int b = 0) : valid(valid), a(a), b(a){}
};
}
}
}
#endif //PYTORCH_DATAMODEL_H
