"""Private, local JSONL events. Never serialize argv, exceptions or plan dictionaries."""
import json
import math
import os
import sys
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from numbers import Integral, Real
from pathlib import Path

_active = ContextVar("timelapse_log", default=None)
_ALLOWED = frozenset("""
inspect probe run develop clean finalize final adjust later deblow video auto raw linear jpg static moving uncertain
nature stars city neutral grid lk ecc source resize master comparison preview
pass fail unavailable not_comparable ok not_required displacement_below_threshold ground_span success failed cancelled warning blocked published unchecked cache measured short unchanged
input selection registration exposure rendering validation encoding output
preflight scene motion choose grade reference crop verify review ffmpeg
grid_fallback insufficient_support drift qc_failed encoder_exit no_convergence
interrupted system_exit invalid_input io_error missing_dependency unexpected
""".split())
_MODULES = {"timelapse","tl_media","recognition","scene_grade","city_light","static_rows",
            "sequence","plan","runlog","deblow","cache_guard","cache_clean","delivery","reference_match","reference_qc"}


_ERRORS = {"SystemExit","KeyboardInterrupt","ValueError","FileNotFoundError","PermissionError",
           "OSError","RuntimeError","MemoryError","TypeError","IndexError","KeyError",
           "ModuleNotFoundError","ImportError","BrokenPipeError","GridTrackingError","error","Other"}

def _safe(value):
    if isinstance(value,str):
        return value if value in _ALLOWED or value in _MODULES or value in _ERRORS else None
    if isinstance(value,bool):
        return value
    if isinstance(value,Integral):
        return int(value)
    if isinstance(value,Real) and math.isfinite(value):
        return float(value)
    return None


def _failure(exc):
    # Location within our code remains useful without exposing exception text.
    tb = exc.__traceback__
    result = {}
    while tb:
        stem = Path(tb.tb_frame.f_code.co_filename).stem
        if stem in _MODULES:
            result.update(module=stem,line=tb.tb_lineno)
        tb = tb.tb_next
    for typ,reason in ((KeyboardInterrupt,"interrupted"),(SystemExit,"system_exit"),
                       (ImportError,"missing_dependency"),(OSError,"io_error"),
                       (ValueError,"invalid_input"),(Exception,"unexpected")):
        if isinstance(exc,typ):
            result["reason"] = reason
            break
    name = type(exc).__name__
    result["error_type"] = name if name in _ERRORS else "Other"
    if isinstance(exc,SystemExit) and isinstance(exc.code,int):
        result["exit_code"] = exc.code
    if isinstance(exc,OSError):
        result["errno"] = exc.errno
    return result


class _Writer:
    def __init__(self,a,version):
        self.start = time.monotonic()
        self.version = version
        self.id = uuid.uuid4().hex
        self.seq = 0
        self.file = None
        if a.no_log:
            return
        try:
            root = (a.log_dir or Path.home()/".timelapse-stabilizer"/"logs").resolve()
            for folder in (a.source,getattr(a,"out",None),getattr(a,"references",None)):
                if folder is not None and (root==folder.resolve() or folder.resolve() in root.parents):
                    raise ValueError("unsafe log directory")
            root.mkdir(mode=0o700,parents=True,exist_ok=True)
            path = root/("run-"+self.id+".jsonl")
            self.file = open(path,"x",encoding="utf-8",opener=lambda p,f: os.open(p,f,0o600))
            if sys.stderr is not None:
                print("run-log:",path.name,file=sys.stderr)
        except (OSError,ValueError,RuntimeError):
            self.disable()

    def disable(self):
        self.close()
        try:
            if sys.stderr is not None:
                print("run-log unavailable; check --log-dir",file=sys.stderr)
        except (OSError,ValueError):
            pass

    def close(self):
        if self.file is not None:
            try:
                self.file.close()
            except (OSError,ValueError):
                pass
            self.file = None

    def emit(self,event,**fields):
        if self.file is None:
            return
        try:
            self.seq += 1
            data = {k:_safe(v) for k,v in fields.items()}
            data.update(schema=1,version=self.version,run_id=self.id,seq=self.seq,
                        utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        elapsed_ms=round((time.monotonic()-self.start)*1000,3),event=event)
            self.file.write(json.dumps(data,allow_nan=False)+"\n")
            self.file.flush()
        except (OSError,ValueError,TypeError,OverflowError):
            self.disable()


def event(name,**fields):
    log = _active.get()
    if log is not None:
        log.emit(name,**fields)


@contextmanager
def session(a,version):
    log = _Writer(a,version)
    token = _active.set(log)
    try:
        event("start",command=a.cmd,input=a.input,limit=a.limit,mode=getattr(a,"mode",None),
              reg=getattr(a,"reg",None),scene=getattr(a,"scene",None),
              references=bool(getattr(a,"references",None)),look=bool(a.look))
        with stage(a.cmd):
            yield
    except BaseException as exc:
        log.emit("finish",status="cancelled" if isinstance(exc,KeyboardInterrupt) else "failed",
                 **_failure(exc))
        raise
    else:
        event("finish",status="success")
    finally:
        _active.reset(token)
        log.close()


@contextmanager
def stage(name):
    start = time.monotonic()
    event("call",stage=name)
    try:
        yield
    except BaseException as exc:
        failure = _failure(exc)
        event("error",stage=name,duration_ms=round((time.monotonic()-start)*1000,3),**failure)
        raise
    else:
        event("return",stage=name,duration_ms=round((time.monotonic()-start)*1000,3))


def traced(name):
    def decorate(fn):
        @wraps(fn)
        def invoke(*args,**kwargs):
            with stage(name):
                return fn(*args,**kwargs)
        return invoke
    return decorate


def decision(plan,scene):
    scores = plan.get("registration_scores",{})
    event("decision",mode=plan.get("selected_mode"),detected=plan.get("mode"),
          scene=scene.get("selected"),detected_scene=scene.get("detected"),
          stars=scene.get("star_samples"),urban=scene.get("city_samples"),
          span_px=plan.get("span_px"),inliers=plan.get("inlier_ratio"),
          reg=plan.get("reg"),smooth=plan.get("smooth"),pairs=scores.get("sample_pairs"),
          grid_error=scores.get("grid",{}).get("relative_error"),
          ecc_error=scores.get("ecc",{}).get("relative_error"))
