"""Shared Phase 7 program checks for simulation and the UART runner."""
import struct


def validate_program(commands: bytes, meta: dict, *, fast: bool):
    if (meta.get("engine")=="fast") != fast:
        raise ValueError("fixture engine does not match --fast selection")
    if not 0 < len(commands) <= (16384 if fast else 32768) or len(commands)%16:
        raise ValueError("invalid command memory size")
    for word, a, b, c in struct.iter_unpack("<4I",commands):
        op = word & 255
        if op==1 and (word not in (1,257) or (a|b)&7 or c==0 or
                      a+c>8388608 or b+c>(65536 if fast else 32768)):
            raise ValueError("invalid DMA command")
        if op==2 and fast and (word,a,b,c)!=(2,0,0x80000000,0):
            raise ValueError("invalid fast RUN command")
