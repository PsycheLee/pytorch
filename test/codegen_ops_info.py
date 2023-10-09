"""
This file is mainly used to transform failed test names into DecorateInfo Object.
"""

from collections import defaultdict
from torch.testing._internal.common_methods_invocations import op_db, python_ref_db
from torch.testing._internal.opinfo.core import DecorateInfo


class GenOpInfo:
    def __init__(self):
        self.class2test = {
            "TestCommon":[
                "test_compare_cpu",
                "test_dtypes",
                "test_errors",
                "test_multiple_devices",
                "test_non_standard_bool_values",
                "test_noncontiguous_samples",
                "test_numpy_ref",
                "test_out",
                "test_out_integral_dtype",
                "test_out_warning",
                "test_pointwise_tag_coverage",
                "test_variant_consistency_eager",
                "test_complex_half_reference_testing"
            ],
            "TestCompositeCompliance":[
                "test_backward",
                "test_forward_ad",
                "test_operator",
            ],
            "TestMathBits":[
                "test_conj_view",
                "test_neg_conj_view",
                "test_neg_view",
            ],
            "TestFakeTensor":[
                "test_fake",
                "test_fake_autocast",
                "test_fake_crossref_backward_amp",
                "test_fake_crossref_backward_no_amp",
                "test_pointwise_ops",
            ],
            "TestTags":["test_tags"]
        }
        self.all_test_name_ = [i for sub in list(self.class2test.values()) for i in sub]
        with open("result.log","r") as f:
            self.unsupported_list = f.readlines()
        self.unsupported_list = [i.strip('\n') for i in self.unsupported_list]
        self.prefix_tree = defaultdict()
        self.all_op_names = defaultdict(list)
        self.summary_dict = defaultdict(lambda: defaultdict(list))
        for op in op_db + python_ref_db:
            if op.variant_test_name is not None:
                self.all_op_names[op.name].append(op.variant_test_name)
        self.create_name_trie()
        self.skip_list = {}

    def create_name_trie(self,):
        for name in [t.split('_') for t in self.all_test_name_]:
            curr_node = self.prefix_tree
            for nxt in name:
                if nxt not in curr_node:
                    curr_node[nxt] = defaultdict()
                curr_node = curr_node[nxt]

    def traverse_name_trie(self, name):
        path, curr_node = [], self.prefix_tree
        for nm in name.split("_"):
            if nm in curr_node:
                path.append(nm)
                curr_node = curr_node[nm]
        return "_".join(path)


    def get_op_name(self, prefix, suffix):
        for key, val in self.all_op_names.items():
            if prefix =="test_python_ref_executor":
                p_contant = ['executor_aten','executor_nvfuser']
            else:
                p_contant = None
            for v in val:
                if not v: key_ = key.replace(".", "_")
                else: key_ = "{}_{}".format(key, v).replace(".", "_")

                if key_ == suffix or p_contant and \
                        ("{}_{}".format(key_, p_contant[0]) == suffix or "{}_{}".format(key_, p_contant[1]) == suffix):
                    return key

    def summarize(self,):
        for name in self.unsupported_list:
            if name.startswith("test_"):
                prefix = self.traverse_name_trie(name)
                suffix = name[len(prefix):]
                tmp = suffix.split("_npu")
                if len(tmp) == 1:
                    dtype, op_name = None, tmp[0][1:]
                elif len(tmp) == 2:
                    dtype, op_name = tmp[1][1:], tmp[0][1:]
                else:
                    raise RuntimeError("Unable to decode specific test name: {}.".format(name))
                op_name_para = self.get_op_name(prefix, op_name)
                op_name = op_name_para if op_name_para else op_name
                self.summary_dict[op_name][prefix].append(dtype)

    def update_skip_list(self, class_name, op_name, func_name, dtype):
        skip_reason = "npu test skipped!"
        template = f"""DecorateInfo(unittest.skip("{skip_reason}"), \'{class_name}\', \'{func_name}\', dtypes=({dtype},))"""
        template_ = f""" DecorateInfo(unittest.skip("{skip_reason}"), \'{class_name}\', \'{func_name}\')"""
        if dtype:
            if op_name not in self.skip_list:
                self.skip_list[op_name] = [template]
            else:
                self.skip_list[op_name].append(template)
        else:
            if op_name not in self.skip_list:
                self.skip_list[op_name] = [template_]
            else:
                self.skip_list[op_name].append(template_)

    def get_class_name(self, func_name):
        for key, value in self.class2test.items():
            if func_name in value:
                return key
        raise RuntimeError("Can't find corresponding class name of test: {}".format(func_name))

    def gen_ops_info(self,):
        self.summarize()
        for op_name in self.summary_dict:
            for func_name in self.summary_dict[op_name]:
                for dtype in self.summary_dict[op_name][func_name]:
                    self.update_skip_list(self.get_class_name(func_name), op_name, func_name, dtype)
        for op_name, lst in self.skip_list.items():
            print("\'" + op_name + "\'", ":", '['+',\n'.join(lst) +']', ",\n")
        return str(self.skip_list)

if __name__ == "__main__":
    g = GenOpInfo()
    g.gen_ops_info()
