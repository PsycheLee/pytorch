from queue import Queue
from collections import defaultdict

from ..prof_bean._op_mark_bean import OpMarkBean
from ..prof_bean._torch_op_node import TorchOpNode

__all__ = []


class TreeBuilder:
    # @classmethod
    # def build_tree(cls, event_list: list, enqueue_list: list) -> TorchOpNode:
    #     if not enqueue_list:
    #         return cls._build_single_tree(event_list, enqueue_list)
    #
    #     tid_event_dict = defaultdict(list)
    #     tid_enqueue_dict = defaultdict(list)
    #     [tid_event_dict[torch_op.tid].append(torch_op) for torch_op in event_list]
    #     [tid_enqueue_dict[enqueue.tid].append(enqueue) for enqueue in enqueue_list]
    #
    #     all_tids = set(tid_event_dict.keys()) & set(tid_enqueue_dict.keys())
    #     result = {}
    #     for tid in all_tids:
    #         events = tid_event_dict.get(tid, [])
    #         enqueues = tid_enqueue_dict.get(tid, [])
    #         result[tid] = cls._build_single_tree(events, enqueues)
    #
    #     return [node for node_list in result.values() for node in node_list]

    @classmethod
    def build_tree(cls, event_list: list, enqueue_list: list) -> TorchOpNode:
        all_node_list = [None] * (len(event_list) + 1)
        event_list = event_list + enqueue_list
        event_list.sort(key=lambda x: x.ts)
        root_node = TorchOpNode()
        last_node = root_node
        index = 0
        all_node_list[index] = root_node
        for event in event_list:
            while last_node:
                if last_node != root_node and event.ts > last_node.end_time:
                    last_node = last_node.parent_node
                    continue
                if event.is_torch_op:
                    tree_node = TorchOpNode(event, last_node)
                    last_node.add_child_node(tree_node)
                    last_node = tree_node
                    index += 1
                    all_node_list[index] = tree_node
                else:
                    if last_node.tid == event.tid:
                        last_node.update_corr_id(event.corr_id)
                break
        return all_node_list

    @classmethod
    def update_tree_node_info(cls, acl_ts: int, root_node: TorchOpNode):
        ts = acl_ts
        corr_id = acl_ts
        matched_child_node = root_node.match_child_node(ts)
        if not matched_child_node:
            return
        node_queue = Queue()
        node_queue.put(matched_child_node)
        while not node_queue.empty():
            tree_node = node_queue.get()
            tree_node.update_corr_id_total(corr_id)
            matched_child_node = tree_node.match_child_node(ts)
            if matched_child_node:
                node_queue.put(matched_child_node)
            else:
                tree_node.update_corr_id_self(corr_id)

    @classmethod
    def match_self_torch_op(cls, ts: int, root_node: TorchOpNode) -> any:
        matched_child_node = root_node.match_child_node(ts)
        if not matched_child_node:
            return None
        node_queue = Queue()
        node_queue.put(matched_child_node)
        while not node_queue.empty():
            tree_node = node_queue.get()
            matched_child_node = tree_node.match_child_node(ts)
            if matched_child_node:
                node_queue.put(matched_child_node)
            else:
                return tree_node
