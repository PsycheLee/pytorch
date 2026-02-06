import unittest
import torch
import torch_npu


class TraceStreamEventTests(unittest.TestCase):
    def test_dynamo_trace_stream_event(self):

        def cus_func(t):
            tmp = torch.add(t, 2)
            event = torch.npu.Event()        
            event.record()
            r = torch.relu(tmp)
            event.wait()
            return r

        def my_backend(gm, example_inputs):
            graph = gm.graph
            print(graph)
            fx_target_list = (node.target for node in graph.nodes)
            assert_target_list = (torch_npu.npu.streams.Event, 
                                "record",
                                "wait")
            for target in assert_target_list:
                self.assertIn(target, fx_target_list)
            return gm   
             
        opt_m = torch.compile(cus_func, backend=my_backend, fullgraph=True, dynamic=False)
        i = torch.randn([3, 3], device="npu:0")
        r = opt_m(i)


if __name__ == '__main__':
    unittest.main()