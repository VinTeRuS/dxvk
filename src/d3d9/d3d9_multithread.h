#pragma once

#include "../util/thread.h"

#include "d3d9_include.h"

namespace dxvk {

  // Android port: the engine drives the device from several threads; on big.LITTLE phones the spinning waiters
  // burn whole cores the main thread and the audio mixer need. A sleeping recursive mutex instead.
#ifdef __ANDROID__
  using D3D9DeviceMutex = dxvk::recursive_mutex;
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