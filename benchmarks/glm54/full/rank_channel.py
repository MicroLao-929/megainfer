"""One-machine, bounded, private CPU coordination independent of NPU groups."""
import hashlib
import json
import os
import socket
import struct


def recv(sock,n):
    buf=bytearray()
    while len(buf)<n:
        part=sock.recv(n-len(buf))
        if not part: raise RuntimeError("rank channel closed")
        buf.extend(part)
    return bytes(buf)


class RankChannel:
    def __init__(self,rank):
        self.rank=rank
        self.peers=[socket.socket(fileno=int(x)) for x in os.environ.pop("GLM_CONTROL_FDS").split(",")]
        if len(self.peers)!=(7 if rank==0 else 1):raise ValueError("missing worker pipe")
        self.epoch=0
        for s in self.peers:s.settimeout(420)

    def order(self,index=None):
        if self.rank:
            index=struct.unpack("!i",recv(self.peers[0],4))[0]
        else:
            buf=struct.pack("!i",index)
            for s in self.peers:s.sendall(buf)
        if index not in range(-1,16) and not (
            os.environ.get("GLM_RESIDENT_SPEC") and -77<=index<=-2
        ):
            raise ValueError("invalid request")
        return index

    def agree(self,obj):
        self.epoch+=1
        key=hashlib.sha256(json.dumps([self.epoch,obj],sort_keys=True).encode()).digest()
        if self.rank:
            self.peers[0].sendall(key)
            return recv(self.peers[0],1)==b"1"
        votes=[recv(s,32) for s in self.peers]
        ok=all(v==key for v in votes)
        for s in self.peers:s.sendall(b"1" if ok else b"0")
        return ok

    def barrier(self):
        if not self.agree("barrier"):
            raise RuntimeError("uncoordinated rank transition")

    def close(self):
        for s in self.peers:s.close()
