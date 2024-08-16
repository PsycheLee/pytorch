#ifndef PYQUEUE_H
#define PYQUEUE_H

#ifdef __cplusplus
extern "C" {
#endif

PyObject* EnCurrentPyqueue(PyFrameObject* frame, int throwflag);

void InitPyqueue();
void FinishPyqueue();

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif // PYQUEUE_H
