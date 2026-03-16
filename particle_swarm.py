#!/usr/bin/env python3
"""Particle Swarm Optimization."""
import random, math, sys

class PSO:
    def __init__(self, fn, dims=2, n_particles=30, bounds=(-10,10)):
        self.fn=fn; self.dims=dims; self.bounds=bounds
        self.particles=[{"pos":[random.uniform(*bounds) for _ in range(dims)],
                         "vel":[random.uniform(-1,1) for _ in range(dims)],
                         "best":None,"best_val":float('inf')} for _ in range(n_particles)]
        self.gbest=None; self.gbest_val=float('inf')
        for p in self.particles:
            v=fn(p["pos"]); p["best"]=p["pos"][:]; p["best_val"]=v
            if v<self.gbest_val: self.gbest=p["pos"][:]; self.gbest_val=v
    def optimize(self, iterations=100, w=0.7, c1=1.5, c2=1.5):
        for it in range(iterations):
            for p in self.particles:
                for d in range(self.dims):
                    r1,r2=random.random(),random.random()
                    p["vel"][d]=w*p["vel"][d]+c1*r1*(p["best"][d]-p["pos"][d])+c2*r2*(self.gbest[d]-p["pos"][d])
                    p["pos"][d]=max(self.bounds[0],min(self.bounds[1],p["pos"][d]+p["vel"][d]))
                v=self.fn(p["pos"])
                if v<p["best_val"]: p["best"]=p["pos"][:]; p["best_val"]=v
                if v<self.gbest_val: self.gbest=p["pos"][:]; self.gbest_val=v
            if it%(iterations//5)==0: print(f"Iter {it:3d}: best={self.gbest_val:.6f}")
        return self.gbest, self.gbest_val

if __name__ == "__main__":
    random.seed(42)
    rastrigin=lambda x: 10*len(x)+sum(xi**2-10*math.cos(2*math.pi*xi) for xi in x)
    pos,val=PSO(rastrigin,dims=3,bounds=(-5.12,5.12)).optimize(200)
    print(f"Best: {[f'{x:.4f}' for x in pos]} val={val:.4f}")
