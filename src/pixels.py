"""Packed row-major masks encode original foreground only, never add pixels."""
import base64,zlib
import numpy as np

def pack(m):
    return base64.b64encode(zlib.compress(np.packbits(m).tobytes())).decode('ascii')

def selected(db,sid,ink):
    row=db.execute('select bits from masks where sample_id=?',(sid,)).fetchone()
    if not row:return ink
    bits=zlib.decompress(base64.b64decode(row[0]))
    m=np.unpackbits(np.frombuffer(bits,dtype='uint8'),count=ink.size).reshape(ink.shape).astype(bool)
    if not m.any() or (m&~ink).any():raise ValueError(sid)
    return m
