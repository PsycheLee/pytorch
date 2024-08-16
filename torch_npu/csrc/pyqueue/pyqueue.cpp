#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <frameobject.h>

#include <thread>
#include <atomic>
#include <iostream>
#include <vector>
#include <memory>

#include <sys/prctl.h>

#include <ATen/ATen.h>
#include <ATen/Tensor.h>
#include <c10/core/TensorImpl.h>
#include <torch/csrc/autograd/python_variable.h>

#include "torch_npu/csrc/pyqueue/pyqueue.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/common/from_blob.h"

std::thread consumer;
std::atomic<int> pyqueue_status;    // 1 -- run, 0 -- exit

const int QUEUE_SIZE = 16384;

std::mutex mtx_pyqueue;
volatile unsigned int head = 0, tail = 0;
std::vector<at::Tensor> inputs_a(QUEUE_SIZE);
std::vector<at::Tensor> inputs_b(QUEUE_SIZE);
std::vector<int> throwflags(QUEUE_SIZE);
std::vector<at::TensorImpl*> outputs(QUEUE_SIZE);

inline bool IsPyqueueEmpty()
{
    return head == tail;
}

inline bool IsPyqueueRunning()
{
    return pyqueue_status.load() == 1;
}

at::Tensor InferShape(PyObject** args)  // torch_add: local list--a, b
{
    at::Tensor a = THPVariable_Unpack(args[0]);
    at::Tensor b = THPVariable_Unpack(args[1]);
    return at_npu::native::from_blob(const_cast<void*>(a.storage().data()), a.sizes(), a.options());
}

void PyqueueEnqueue(PyFrameObject* frame, int throwflag, const at::Tensor &output)
{
    std::lock_guard<std::mutex> lock(mtx_pyqueue);
    PyObject** args = frame->f_localsplus;
    at::Tensor a = THPVariable_Unpack(args[0]);
    at::Tensor b = THPVariable_Unpack(args[1]);
    inputs_a[tail] = at_npu::native::from_blob(const_cast<void*>(a.storage().data()), a.sizes(), a.options());
    inputs_b[tail] = at_npu::native::from_blob(const_cast<void*>(b.storage().data()), b.sizes(), b.options());
    throwflags[tail] = throwflag;
    outputs[tail] = output.unsafeGetTensorImpl();

    tail = (tail + 1) & (QUEUE_SIZE - 1);
}

PyObject* EnCurrentPyqueue(PyFrameObject* frame, int throwflag)
{
    auto output = InferShape(frame->f_localsplus);
    PyqueueEnqueue(frame, throwflag, output);
    return THPVariable_Wrap(output);
}

void PyqueueDequeue()
{
    if (IsPyqueueEmpty()) {
        return;
    }

    at::Tensor result = inputs_a[head] + inputs_b[head];
    outputs[head]->set_storage_keep_dtype(std::move(result.storage()));

    head = (head + 1) & (QUEUE_SIZE - 1);
}

void StartPyqueue(c10::DeviceIndex device_id)
{
    if (prctl(PR_SET_NAME, ("pyqueue_thread")) != 0) {
        // ASCEND_LOGE("set thread name failed!");
    }

    auto ret = c10_npu::SetDevice(device_id);

    while (IsPyqueueRunning() || !IsPyqueueEmpty()) {
        PyqueueDequeue();
    }
}

void InitPyqueue()
{
    int device_id = 0;
    auto ret = c10_npu::GetDevice(&device_id);
    std::thread cur_consumer(StartPyqueue, device_id);
    consumer = std::move(cur_consumer);
    pyqueue_status.store(1);
}

void FinishPyqueue()
{
    if (consumer.joinable()) {
        pyqueue_status.store(0);
        consumer.join();
    }
}
