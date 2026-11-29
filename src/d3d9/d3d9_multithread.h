#pragma once

#include "../util/thread.h"

#include <atomic>
#include <mutex>
#include <pthread.h>

#include "d3d9_include.h"

namespace dxvk {

  // Android port: the engine drives the device from several threads; on big.LITTLE phones the spinning waiters
  // burn whole cores the main thread and the audio mixer need. A sleeping recursive mutex instead.
#ifdef __ANDROID__
  // Spins briefly (bounded) before sleeping: the lock changes hands between the engine's threads thousands of times
  // a frame, and a plain pthread mutex then pays a futex wake on most unlocks (~7-10% of the render thread on a
  // Pixel 6). The spin is short, so waiters no longer burn whole cores as the unbounded spinlock did.
  class D3D9DeviceMutex {
  public:
    void lock() {
      const pthread_t self = pthread_self();
      if (m_owner.load(std::memory_order_relaxed) == self) {
        ++m_count;
        return;
      }
      for (uint32_t i = 0; i < 256; ++i) {
        if (m_mutex.try_lock())
          return own(self);
#if defined(__aarch64__)
        __asm__ __volatile__("yield");
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
      m_mutex.lock();
      own(self);
    }
    void unlock() {
      if (--m_count == 0) {
        m_owner.store(pthread_t(), std::memory_order_relaxed);
        m_mutex.unlock();
      }
    }
    bool try_lock() {
      const pthread_t self = pthread_self();
      if (m_owner.load(std::memory_order_relaxed) == self) {
        ++m_count;
        return true;
      }
      if (!m_mutex.try_lock())
        return false;
      own(self);
      return true;
    }
  private:
    void own(pthread_t self) {
      m_owner.store(self, std::memory_order_relaxed);
      m_count = 1;
    }
    std::mutex m_mutex;
    std::atomic<pthread_t> m_owner{};
    uint32_t m_count = 0;
  };
#else
  using D3D9DeviceMutex = sync::RecursiveSpinlock;
#endif

  /**
   * \brief Device lock
   *
   * Lightweight RAII wrapper that implements
   * a subset of the functionality provided by
   * \c std::unique_lock, with the goal of being
   * cheaper to construct and destroy.
   */
  class D3D9DeviceLock {

  public:

    D3D9DeviceLock()
      : m_mutex(nullptr) { }

    D3D9DeviceLock(D3D9DeviceMutex& mutex)
      : m_mutex(&mutex) {
      mutex.lock();
    }

    D3D9DeviceLock(D3D9DeviceLock&& other)
      : m_mutex(other.m_mutex) {
      other.m_mutex = nullptr;
    }

    D3D9DeviceLock& operator = (D3D9DeviceLock&& other) {
      if (m_mutex)
        m_mutex->unlock();

      m_mutex = other.m_mutex;
      other.m_mutex = nullptr;
      return *this;
    }

    ~D3D9DeviceLock() {
      if (m_mutex != nullptr)
        m_mutex->unlock();
    }

  private:

    D3D9DeviceMutex* m_mutex;

  };


  /**
   * \brief D3D9 context lock
   */
  class D3D9Multithread {

  public:

    D3D9Multithread(
      BOOL                  Protected);

    D3D9DeviceLock AcquireLock() {
      return m_protected
        ? D3D9DeviceLock(m_mutex)
        : D3D9DeviceLock();
    }

    // Android port: the device mutex if the device is multithreaded, for Present to drop it while it waits.
    D3D9DeviceMutex* Mutex() {
      return m_protected ? &m_mutex : nullptr;
    }

  private:

    BOOL            m_protected;

    D3D9DeviceMutex m_mutex;

  };

}