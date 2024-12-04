//
// Created by liyou on 2024/12/3.
//
#pragma once
#ifndef DYNO_SINGLETON_H
#define DYNO_SINGLETON_H
#include <memory>
namespace torch_npu{
namespace profiler{
namespace dyno{
template<typename T>
class Singleton{
public:
    static T *GetInstance() noexcept(std::is_nothrow_constructible<T>::value) {
        static T instance;
        return &instance;
    }
    virtual ~Singleton() = default;

protected:
    explicit Singleton() = default;

};
}
}
}
#endif //DYNO_SINGLETON_H
