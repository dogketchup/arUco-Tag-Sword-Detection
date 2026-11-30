"""Hardware acceleration: what this machine / OpenCV build can use, and the OpenCL switch.

OpenCL goes through OpenCV's transparent API (T-API): with it on, ArUco detection runs on a cv2.UMat, so the
image work (adaptive thresholds, contours prep) is done on the OpenCL device. It needs an OpenCL runtime (ICD),
e.g. NVIDIA's driver, Intel's compute runtime, or Mesa rusticl (`sudo apt install mesa-opencl-icd`, and for
nouveau `RUSTICL_ENABLE=nouveau`). CUDA would need an OpenCV build with CUDA; it is reported, not switchable:
the ArUco detector has no CUDA implementation.
"""
import glob
import os

import cv2

_VENDORS = {'0x10de': 'NVIDIA', '0x8086': 'Intel', '0x1002': 'AMD'}


def gpus():
    """[{'name', 'pci', 'driver'}] for each DRM card (Linux sysfs)."""
    out = []
    for card in sorted(glob.glob('/sys/class/drm/card[0-9]')):
        dev = os.path.join(card, 'device')
        try:
            vendor = open(os.path.join(dev, 'vendor')).read().strip()
            device = open(os.path.join(dev, 'device')).read().strip()
            driver = os.path.basename(os.path.realpath(os.path.join(dev, 'driver')))
        except OSError:
            continue
        out.append({'name': f'{_VENDORS.get(vendor, vendor)} {vendor[2:]}:{device[2:]}', 'pci': os.path.basename(os.path.realpath(dev)),
                    'driver': driver})
    return out


def opencl_info():
    """{'available': bool, 'device': str | None, 'reason': str | None}"""
    if not cv2.ocl.haveOpenCL():
        g = gpus()
        hint = ''
        if any(x['driver'] == 'nouveau' for x in g):
            hint = ' (nouveau GPU: try `sudo apt install mesa-opencl-icd` and run with RUSTICL_ENABLE=nouveau)'
        return {'available': False, 'device': None, 'reason': 'no OpenCL runtime (ICD) found' + hint}
    try:
        d = cv2.ocl.Device.getDefault()
        name = f'{d.name()} ({d.vendorName()}, OpenCL {d.OpenCLVersion() if hasattr(d, "OpenCLVersion") else d.version()})'
    except cv2.error as e:
        return {'available': False, 'device': None, 'reason': f'OpenCL device error: {e}'}
    return {'available': True, 'device': name, 'reason': None}


def cuda_info():
    if not hasattr(cv2, 'cuda'):
        return {'available': False, 'devices': 0, 'reason': 'this OpenCV build has no CUDA module'}
    try:
        n = cv2.cuda.getCudaEnabledDeviceCount()
    except cv2.error as e:
        return {'available': False, 'devices': 0, 'reason': str(e)}
    if n <= 0:
        return {'available': False, 'devices': 0,
                'reason': 'OpenCV built without CUDA (pip opencv-python), or no NVIDIA driver / CUDA device'}
    return {'available': True, 'devices': n, 'reason': 'not used: ArUco detection has no CUDA implementation'}


def set_opencl(on):
    """Switch OpenCV's OpenCL (T-API) use; raises ValueError when it is not available."""
    if on and not cv2.ocl.haveOpenCL():
        raise ValueError(opencl_info()['reason'])
    cv2.ocl.setUseOpenCL(bool(on))


def opencl_on():
    return bool(cv2.ocl.haveOpenCL() and cv2.ocl.useOpenCL())


def status():
    return {'opencl': {**opencl_info(), 'on': opencl_on()}, 'cuda': cuda_info(), 'gpus': gpus(),
            'cpu': {'cores': os.cpu_count(), 'opencv_threads': cv2.getNumThreads()}}


# OpenCV turns OpenCL on by default when a runtime exists; the tracker starts with it OFF (opt in: --opencl or
# the web UI), so results do not change silently on machines that happen to have an ICD.
cv2.ocl.setUseOpenCL(False)
