#ifndef FLOP_COUNT_IMPL_H
#define FLOP_COUNT_IMPL_H

class FlopCountImpl {
public:
    bool isEnabled;
    bool isPaused;
    int64_t recordedCount;
    int64_t traversedCount;

    static FlopCountImpl& GetInstance();
    void enable();
    void disable();
    void pause();
    void resume();
    void reset();

private:
    FlopCountImpl() : isEnabled(false),  isPaused(false), recordedCount(0), traversedCount(0) {}
};

#endif // FLOP_COUNT_IMPL_H
