import argparse
import json
import math
import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

RES, TEX, MESH_N = 2048, 4096, 449
GEN_VERSION = 7
P0 = 0.25
BANK_WALL_Z = -0.12
WALL_BOTTOM, WALL_TOP = -3.5, 3.0
WALL_CELL, WALL_THICK = 0.5, 0.3
BOAT_WIDTH = 0.85
BAY_DIST = np.array([0, 10, 35, 75, 150, 300, 600, 1200], dtype=float)
BAY_DEPTH = np.array([0.33, 0.37, 0.48, 0.62, 0.78, 0.93, 1.08, 1.2])

PAL = {
    'golden': dict(low=(0.45, 0.52, 0.20), mid_a=(0.62, 0.56, 0.24), mid_b=(0.66, 0.57, 0.30), high=(0.52, 0.46, 0.27), sal=(0.58, 0.38, 0.20)),
    'maroon': dict(low=(0.30, 0.34, 0.24), mid_a=(0.40, 0.30, 0.25), mid_b=(0.46, 0.33, 0.25), high=(0.33, 0.21, 0.21), sal=(0.48, 0.20, 0.18)),
    'green': dict(low=(0.34, 0.50, 0.16), mid_a=(0.48, 0.56, 0.22), mid_b=(0.56, 0.58, 0.28), high=(0.40, 0.44, 0.24), sal=(0.50, 0.52, 0.22)),
    'olive': dict(low=(0.36, 0.42, 0.20), mid_a=(0.50, 0.48, 0.26), mid_b=(0.58, 0.50, 0.30), high=(0.42, 0.36, 0.24), sal=(0.58, 0.34, 0.20)),
}

def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)

def lerp(a, b, t):
    return a + (b - a) * t

class Marsh:
    def __init__(self, seed, size=300.0, res=2048):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.L = float(size)
        self.R = int(res)
        self.px = self.L / self.R
        self.p = {}

    def fbm(self, scale_m, octaves=4, persistence=0.5, n=None):
        n = n or self.R
        out = np.zeros((n, n), np.float32)
        amp, tot = 1.0, 0.0
        for o in range(octaves):
            feat_px = max(scale_m / (self.L / n) / (2 ** o), 1.5)
            m = int(min(n, max(6, math.ceil(n / feat_px * 3))))
            c = ndi.gaussian_filter(self.rng.standard_normal((m, m)).astype(np.float32), 1.0, mode='reflect')
            c /= c.std() + 1e-9
            out += amp * ndi.zoom(c, n / m, order=3, mode='reflect')[:n, :n] if m < n else amp * c
            tot += amp
            amp *= persistence
        out /= tot
        return out / (out.std() + 1e-9)

    def draw_params(self):
        r, p = self.rng, self.p
        p['seed'] = self.seed
        p['generator_version'] = GEN_VERSION
        p['bay_frac'] = float(r.uniform(0.10, 0.28))
        p['shore_rag_amp'] = float(r.uniform(8, 28))
        p['shore_rag_scale'] = float(r.uniform(35, 90))
        p['node_spacing'] = float(r.uniform(15, 26))
        p['density_scale'] = float(r.uniform(60, 160))
        p['outlet_gap'] = [float(r.uniform(45, 80)), float(r.uniform(90, 170))]
        p['width_gain'] = float(r.uniform(0.45, 1.0))
        p['min_width'] = float(BOAT_WIDTH * r.uniform(2.0, 3.0))
        p['max_width'] = float(r.uniform(9, 16))
        p['link_prob'] = float(r.uniform(0.08, 0.28))
        p['min_loop_ratio'] = float(r.uniform(3.5, 7.0))
        p['prune_prob'] = float(r.uniform(0.25, 0.55))
        p['target_marsh_water'] = float(r.uniform(0.09, 0.20))
        p['width_scale'] = 1.0
        p['depth_jitter'] = float(r.uniform(0.15, 0.35))
        p['n_ponds'] = int(r.integers(4, 28))
        p['pond_size_med'] = float(r.uniform(6, 14))
        p['pond_connect_prob'] = float(r.uniform(0.2, 0.7))
        p['platform_noise'] = float(r.uniform(0.03, 0.10))
        p['bay_depth_scale'] = float(r.uniform(0.8, 1.5))
        p['n_bites'] = int(r.integers(3, 14))
        p['season'] = float(r.uniform(0, 1))
        p['turbidity'] = float(r.uniform(0, 1))
        p['fringe_width'] = float(r.uniform(1.0, 3.5))
        p['mid_width'] = float(r.uniform(18, 60))
        p['patchiness'] = float(r.uniform(0.4, 1.0))
        p['salicornia_red'] = float(r.uniform(0, 1))
        p['mud_amount'] = float(r.uniform(0.5, 1.2))
        p['flat_amount'] = float(r.uniform(0.0, 0.7))
        p['sand_shoal'] = float(r.uniform(0.0, 1.0))
        pal = list(PAL)
        pa, pb = [pal[i] for i in r.permutation(len(pal))[:2]]
        p['palette'] = [pa, pb, float(r.uniform(0, 1))]
        p['water_hue'] = float(r.uniform(0, 1))
        p['sun_azimuth_deg'] = float(r.uniform(0, 360))
        p['sun_elevation_deg'] = float(r.uniform(32, 70))
        p['sun_warmth'] = float(r.uniform(0, 1))
        p['wave_amp'] = float(r.uniform(0.005, 0.04))
        p['wave_len'] = float(r.uniform(3, 9))
        p['wind_speed'] = float(r.uniform(0, 3.5))
        p['wind_dir_deg'] = float(r.uniform(0, 360))
        p['current'] = [float(x) for x in r.uniform(-0.08, 0.08, 2)]

    def stamp(self, drop, cx, cy, w, depth):
        r_m = 0.53 * w
        rp = int(r_m / self.px) + 2
        ci, cj = int(cy / self.px), int(cx / self.px)
        i0, i1, j0, j1 = max(ci - rp, 0), min(ci + rp + 1, self.R), max(cj - rp, 0), min(cj + rp + 1, self.R)
        if i0 >= i1 or j0 >= j1:
            return
        yy = (np.arange(i0, i1)[:, None] + 0.5) * self.px - cy
        xx = (np.arange(j0, j1)[None, :] + 0.5) * self.px - cx
        s = np.clip(1 - (xx * xx + yy * yy) / (r_m * r_m), 0, 1) ** 0.4 * (P0 + depth)
        sub = drop[i0:i1, j0:j1]
        np.maximum(sub, s, out=sub)
        if w > 5.0:
            sw = self.wide[i0:i1, j0:j1]
            np.maximum(sw, s, out=sw)

    def draw_edge(self, drop, A, B, wa, wb, depth_jit):
        r = self.rng
        A, B = np.asarray(A, float), np.asarray(B, float)
        d = B - A
        ln = float(np.hypot(*d)) + 1e-9
        ds = max(0.35, min(1.5, 0.6 * min(wa, wb)))
        n = max(8, int(ln * 1.15 / ds))
        t = np.linspace(0, 1, n)
        nrm = np.array([-d[1], d[0]]) / ln
        disp = np.zeros(n)
        for k in (1, 2, 3):
            disp += ln * float(r.uniform(-0.2, 0.2)) / k ** 1.3 * np.sin(math.pi * k * t)
        disp += ln * float(r.uniform(0.01, 0.05)) * np.sin(2 * math.pi * float(r.uniform(2.5, 5)) * t + float(r.uniform(0, 6.28))) * np.sin(math.pi * t)
        pts = A[None, :] + d[None, :] * t[:, None] + nrm[None, :] * disp[:, None]
        wid = lerp(wa, wb, t)
        for (x, y), w in zip(pts, wid):
            self.stamp(drop, x, y, float(w), min(3.0, 0.25 + 0.2 * w) * depth_jit)
        return pts

    def network(self, drop, sd):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        from scipy.spatial import Delaunay
        r, p, L = self.rng, self.p, self.L
        by = p['bay_frac'] * L
        s0 = p['node_spacing']
        dens = np.clip(0.28 + 0.95 * smoothstep(-1.0, 1.0, self.fbm(p['density_scale'], 3, n=96)), 0.08, 1.0)
        nodes = []
        g = np.arange(s0 / 2, L, s0)
        for gy in g:
            for gx in g:
                x = gx + float(r.uniform(-0.45, 0.45)) * s0
                y = gy + float(r.uniform(-0.45, 0.45)) * s0
                if not (4 < x < L - 4 and by + 10 < y < L - 4):
                    continue
                if r.random() < dens[int(y / L * 95), int(x / L * 95)] ** 1.3:
                    nodes.append((x, y))
        n_in = len(nodes)
        outlets, x = [], float(r.uniform(0.03, 0.12) * L)
        while x < L * 0.97:
            outlets.append((x, by - 25.0 + float(r.uniform(-6, 6))))
            x += float(r.uniform(*p['outlet_gap']))
        nodes += outlets
        pts = np.array(nodes)
        N = len(pts)
        out_idx = np.arange(n_in, N)
        tri = Delaunay(pts)
        edges = set()
        for sx in tri.simplices:
            for i in range(3):
                a_, b_ = int(sx[i]), int(sx[(i + 1) % 3])
                edges.add((min(a_, b_), max(a_, b_)))
        E = []
        for a_, b_ in edges:
            ln = float(np.hypot(*(pts[a_] - pts[b_])))
            if ln > 4.2 * s0 or (a_ >= n_in and b_ >= n_in):
                continue
            E.append((a_, b_, ln))
        cost = np.array([e[2] * float(r.uniform(0.65, 1.6)) for e in E])
        rows = [e[0] for e in E] + [e[1] for e in E]
        cols = [e[1] for e in E] + [e[0] for e in E]
        G = coo_matrix((np.concatenate([cost, cost]), (rows, cols)), shape=(N, N)).tocsr()
        dist, pred, _src = dijkstra(G, directed=False, indices=out_idx, return_predecessors=True, min_only=True)
        order = np.argsort(-np.where(np.isfinite(dist), dist, -1))
        acc = np.ones(N)
        acc[out_idx] = 0
        for v in order:
            if np.isfinite(dist[v]) and pred[v] >= 0:
                acc[pred[v]] += acc[v] if v < n_in else 0
        k = p['width_gain'] * p['width_scale']
        wnode = np.clip(p['min_width'] + k * (np.sqrt(np.maximum(acc, 1)) - 1) * r.uniform(0.85, 1.2, N), p['min_width'], p['max_width'])
        wnode[out_idx] = np.maximum(wnode[out_idx], p['min_width'])
        tree = {}
        for v in range(n_in):
            if np.isfinite(dist[v]) and pred[v] >= 0:
                tree[(int(pred[v]), v)] = True
        tr = [(a_, b_) for (a_, b_) in tree]
        wt = {(a_, b_): ln for a_, b_, ln in E}
        Gt = coo_matrix(([wt.get((min(a_, b_), max(a_, b_)), 1.0) for a_, b_ in tr] * 2,
                         ([a_ for a_, b_ in tr] + [b_ for a_, b_ in tr], [b_ for a_, b_ in tr] + [a_ for a_, b_ in tr])), shape=(N, N)).tocsr()
        links = []
        for a_, b_, ln in E:
            if (a_, b_) in tree or (b_, a_) in tree:
                continue
            if ln < 3.2 * s0 and r.random() < p['link_prob']:
                td = dijkstra(Gt, directed=False, indices=a_, limit=p['min_loop_ratio'] * ln + 1.0)[b_]
                if not np.isfinite(td):
                    links.append((a_, b_))
        deg = np.zeros(N, int)
        for (a_, b_) in list(tree) + links:
            deg[a_] += 1
            deg[b_] += 1
        drawn_pts = {}
        n_drawn = 0
        for (a_, b_) in tree:
            if deg[b_] == 1 and r.random() < p['prune_prob']:
                continue
            jit = float(r.uniform(1 - p['depth_jitter'], 1 + p['depth_jitter']))
            ejit = float(r.uniform(0.65, 1.45))
            drawn_pts[(a_, b_)] = self.draw_edge(drop, pts[a_], pts[b_], wnode[a_] * ejit, wnode[b_] * ejit, jit)
            n_drawn += 1
        for (a_, b_) in links:
            f = float(r.uniform(0.4, 0.85))
            wa = max(p['min_width'], f * wnode[a_]) if a_ < n_in else p['min_width']
            wb = max(p['min_width'], f * wnode[b_]) if b_ < n_in else p['min_width']
            self.draw_edge(drop, pts[a_], pts[b_], wa, wb, float(r.uniform(0.8, 1.2)))
            n_drawn += 1
        best, bw = None, -1
        for (a_, b_), pp in drawn_pts.items():
            if a_ >= n_in and wnode[b_] > bw:
                best, bw = (a_, b_), wnode[b_]
        if best is None:
            best = next(iter(drawn_pts))
        pp = drawn_pts[best]
        i = int(0.6 * (len(pp) - 1))
        h = pp[min(i + 3, len(pp) - 1)] - pp[max(i - 3, 0)]
        p['boat_xy_pre'] = [float(pp[i][0]), float(pp[i][1])]
        p['boat_heading_pre'] = float(math.atan2(h[1], h[0]))

    def build(self):
        r, p, R, L, px = self.rng, self.p, self.R, self.L, self.px
        self.draw_params()
        drop = np.zeros((R, R), np.float32)
        yy = (np.arange(R)[:, None] + 0.5) * px
        xx = (np.arange(R)[None, :] + 0.5) * px

        shore = (p['bay_frac'] * L + p['shore_rag_amp'] * self.fbm(p['shore_rag_scale'], 3) +
                 0.25 * p['shore_rag_amp'] * self.fbm(8, 3))
        sd = shore - yy
        for _ in range(p['n_bites']):
            bx, by = r.uniform(0.05 * L, 0.95 * L), p['bay_frac'] * L + r.uniform(0, 60)
            rad = r.uniform(5, 22)
            sd = sd + rad * np.exp(-(((xx - bx) ** 2 + (yy - by) ** 2) / (2 * (0.55 * rad) ** 2))) * 0.8

        rng_state = r.bit_generator.state
        marsh_zone = sd < -6.0
        for it in range(5):
            r.bit_generator.state = rng_state
            drop[:] = 0
            self.wide = np.zeros((R, R), np.float32)
            self.network(drop, sd)
            frac = float((drop[marsh_zone] > P0 * 1.1).mean())
            if abs(frac - p['target_marsh_water']) < 0.015:
                break
            p['width_scale'] *= float(np.clip((p['target_marsh_water'] / max(frac, 1e-3)) ** 0.7, 0.55, 1.6))

        water_now = drop > P0 * 1.1
        d_to_creek = ndi.distance_transform_edt(~water_now) * px
        ponds = []
        tries = 0
        while len(ponds) < p['n_ponds'] and tries < 600:
            tries += 1
            cx, cy = r.uniform(0.04 * L, 0.96 * L), r.uniform(p['bay_frac'] * L + 30, 0.97 * L)
            a = float(np.clip(r.lognormal(math.log(p['pond_size_med']), 0.5), 3, 38))
            b = a * float(r.uniform(0.45, 1.0))
            ci, cj = int(cy / px), int(cx / px)
            if d_to_creek[ci, cj] < max(a, b) * 1.4 + 3:
                continue
            ponds.append((cx, cy, a, b, float(r.uniform(0, math.pi)), float(r.uniform(0.2, 0.75))))
        rag = self.fbm(10, 3)
        for (cx, cy, a, b, rot, dep) in ponds:
            R_ext = int(max(a, b) * 1.5 / px) + 2
            ci, cj = int(cy / px), int(cx / px)
            i0, i1, j0, j1 = max(ci - R_ext, 0), min(ci + R_ext + 1, R), max(cj - R_ext, 0), min(cj + R_ext + 1, R)
            ys, xs = yy[i0:i1] - cy, xx[:, j0:j1] - cx
            u = xs * math.cos(rot) + ys * math.sin(rot)
            v = -xs * math.sin(rot) + ys * math.cos(rot)
            dd = np.sqrt((u / a) ** 2 + (v / b) ** 2) * (1 + 0.12 * rag[i0:i1, j0:j1])
            s = np.clip(1 - dd * dd, 0, 1) ** 0.7 * (P0 + dep)
            sub = drop[i0:i1, j0:j1]
            np.maximum(sub, s, out=sub)
        water_now = drop > P0 * 1.1
        for (cx, cy, a, b, rot, dep) in ponds:
            if r.random() > p['pond_connect_prob']:
                continue
            dist, idx = ndi.distance_transform_edt(~(water_now & (np.hypot(xx - cx, yy - cy) > max(a, b) * 1.5)), return_indices=True)
            ci, cj = int(cy / px), int(cx / px)
            ti, tj = idx[0][ci, cj], idx[1][ci, cj]
            tx, ty = (tj + 0.5) * px, (ti + 0.5) * px
            n = max(2, int(math.hypot(tx - cx, ty - cy) / 0.5))
            w = float(r.uniform(0.8, 1.8))
            wob = float(r.uniform(0.5, 2.5))
            ph = r.uniform(0, 6.28)
            for k in range(n + 1):
                t = k / n
                nx_, ny_ = -(ty - cy), (tx - cx)
                nn = math.hypot(nx_, ny_) + 1e-9
                off = wob * math.sin(ph + t * 6.2 * (1 + wob / 3)) * math.sin(math.pi * t)
                self.stamp(drop, cx + (tx - cx) * t + nx_ / nn * off, cy + (ty - cy) * t + ny_ / nn * off, w, 0.35)

        plat = P0 + p['platform_noise'] * (0.8 * self.fbm(45, 4) + 0.5 * self.fbm(6, 3))
        wide_d = ndi.distance_transform_edt(~(self.wide > 0.3)).astype(np.float32) * px
        reach = 5.0 + 18.0 * p['flat_amount']
        fm = (1 - smoothstep(0.35 * reach, reach, wide_d + 10.0 * self.fbm(30, 3))) * smoothstep(-0.7, 0.3, self.fbm(55, 3)) * p['flat_amount']
        plat = plat * (1 - fm) + (-0.03 + 0.10 * self.fbm(14, 3)) * fm
        self.flat = fm.astype(np.float32)
        z_marsh = plat - drop * (1 - smoothstep(4.0, 28.0, sd))

        dist = np.clip(sd, 0, None)
        depth_bay = np.interp(dist, BAY_DIST, BAY_DEPTH) * p['bay_depth_scale']
        depth_bay = depth_bay * (1 + 0.08 * self.fbm(40, 3)) + 0.02 * self.fbm(7, 3)
        z_bay = -np.clip(depth_bay, 0.12, None)
        flat = np.clip(self.fbm(20, 3) - 0.35, 0, None)
        z_bay = z_bay + flat * 0.3 * np.exp(-dist / 14.0) * p['mud_amount']
        wb = smoothstep(-4.0, 4.0, sd)
        z = np.minimum((1 - wb) * z_marsh + wb * z_bay, z_marsh)
        z = np.minimum(z, np.where(sd > 0, np.minimum(z_marsh, z_bay), 1e9))
        z = z.astype(np.float32)

        p['bay_floor_at_edge'] = float(-np.mean(z[:6, :]))
        return z

    def make_texture(self, z, tex=4096):
        r, p, R, px = self.rng, self.p, self.R, self.px
        water = z < 0
        d_water = ndi.distance_transform_edt(~water).astype(np.float32) * px
        d_land = ndi.distance_transform_edt(water).astype(np.float32) * px
        season = p['season']
        flat = self.flat[..., None]
        jit = lambda c, a=0.04: np.clip(np.array(c) + r.uniform(-a, a, 3), 0, 1)
        pa, pb, pt = p['palette']
        col = lambda key: jit(lerp(np.array(PAL[pa][key]), np.array(PAL[pb][key]), pt))
        spart, mid_a, mid_b, high, sal = col('low'), col('mid_a'), col('mid_b'), col('high'), col('sal')
        sand = jit((0.74, 0.71, 0.58))
        mud_dry, mud_wet = jit((0.46, 0.42, 0.34)), jit((0.20, 0.20, 0.18))
        w_shallow = lerp(lerp(jit((0.36, 0.46, 0.50)), jit((0.34, 0.66, 0.62)), p['water_hue']), jit((0.42, 0.55, 0.38)), p['turbidity'] * 0.5)
        w_deep = lerp(lerp(jit((0.12, 0.22, 0.30)), jit((0.05, 0.30, 0.38)), p['water_hue']), jit((0.12, 0.28, 0.26)), p['turbidity'] * 0.5)

        n_patch = self.fbm(18, 4)
        n_patch2 = self.fbm(55, 3)
        zone = d_water + 6.0 * self.fbm(30, 3) + 2.0 * n_patch
        f = 1 - smoothstep(p['fringe_width'] * 0.6, p['fringe_width'] * 1.4, zone)
        m = smoothstep(p['fringe_width'] * 0.8, p['fringe_width'] * 2.2, zone) * (1 - smoothstep(p['mid_width'] * 0.6, p['mid_width'] * 1.5, zone))
        h = smoothstep(p['mid_width'] * 0.6, p['mid_width'] * 1.5, zone)
        mixsel = smoothstep(-0.15, 0.15, n_patch2 * p['patchiness'])[..., None]
        salmask = (smoothstep(0.35, 0.9, self.fbm(14, 3) * p['patchiness'] + 0.3 * n_patch) * p['salicornia_red'] * m)[..., None]
        veg = (f[..., None] * spart + m[..., None] * (mid_a * mixsel + mid_b * (1 - mixsel)) + h[..., None] * high)
        veg = veg * (1 - salmask) + sal * salmask
        veg = veg / np.clip((f + m + h)[..., None], 1e-3, None)
        veg = veg * (1 + 0.06 * p['patchiness'] * n_patch[..., None])
        dead = smoothstep(0.9, 1.6, self.fbm(9, 2) + 0.4 * n_patch2)[..., None] * (0.25 + 0.5 * season)
        veg = lerp(veg, np.array([0.70, 0.62, 0.38]), dead * 0.45)

        mudmask = np.exp(-(((z + 0.03) / (0.11 * p['mud_amount'] + 0.04)) ** 2)) * (0.6 + 0.4 * smoothstep(-0.2, 0.9, self.fbm(12, 3)))
        mud_w = 0.5 + 1.2 * p['mud_amount'] * smoothstep(-1.0, 1.2, self.fbm(10, 3))
        mudmask = np.clip(np.maximum(mudmask, np.exp(-d_water / mud_w) * (d_water > 0)), 0, 1)[..., None]
        mudcol = lerp(mud_dry, mud_wet, smoothstep(-0.1, 0.1, -z)[..., None])
        depth = np.clip(-z, 0, None)
        t = 1 - np.exp(-depth / (0.55 + 0.9 * (1 - p['turbidity'])))
        wcol = lerp(w_shallow, w_deep, t[..., None])
        swirl = self.fbm(24, 2)[..., None] * 0.7
        wcol = wcol * (1 + 0.05 * swirl) + (np.array([0.38, 0.36, 0.28]) - wcol) * (0.18 * smoothstep(0.2, 1.4, swirl[..., 0]) * p['turbidity'])[..., None]
        wcol = lerp(wcol, np.array([0.55, 0.72, 0.66]), (np.exp(-depth / 0.30) * (0.3 + 0.5 * p['sand_shoal']))[..., None] + 0.5 * flat)
        wcol = lerp(wcol, mudcol, np.exp(-d_land[..., None] / 1.1) * 0.25)
        land_img = lerp(lerp(veg, mudcol, mudmask), sand, np.clip(flat * 1.4, 0, 1) * 0.85)
        wmask = smoothstep(-0.015, 0.005, -z)[..., None]
        img = lerp(land_img, wcol, wmask)
        img = np.clip(img, 0, 1).astype(np.float32)

        big = np.stack([ndi.zoom(img[..., c], tex / R, order=3) for c in range(3)], -1)
        big = np.clip(big, 0, 1)
        g = ndi.gaussian_filter(r.standard_normal((tex, tex)).astype(np.float32), 0.9)
        g /= g.std() + 1e-9
        g2c = r.standard_normal((tex // 6, tex // 6)).astype(np.float32)
        g2 = ndi.zoom(g2c, tex / g2c.shape[0], order=1)
        land_up = ndi.zoom((1 - wmask[..., 0]).astype(np.float32), tex / R, order=1)
        big *= (1 + (0.10 * g + 0.04 * g2) * (0.4 + 0.6 * land_up))[..., None]
        return np.clip(big, 0, 1)

    def export(self, out_dir, z, tex_img):
        L, R = self.L, self.R
        coll_n = int(L / 0.7) + 1
        os.makedirs(os.path.join(out_dir, 'terrain', 'meshes'), exist_ok=True)

        def sample(n):
            zz = ndi.gaussian_filter(z, max(0.5, R / n / 2.0))
            ii = np.linspace(0, R - 1, n)
            gi, gj = np.meshgrid(ii, ii, indexing='ij')
            return ndi.map_coordinates(zz, [gi, gj], order=1)

        def write_obj(path, hz, uv, mtl=None):
            n = hz.shape[0]
            xs = np.linspace(-L / 2, L / 2, n)
            X, Y = np.meshgrid(xs, xs)
            gy, gx = np.gradient(hz, xs, xs)
            nrm = np.stack([-gx, -gy, np.ones_like(hz)], -1)
            nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
            with open(path, 'w') as f:
                if mtl:
                    f.write(f'mtllib {mtl}\nusemtl marsh\n')
                np.savetxt(f, np.column_stack([X.ravel(), Y.ravel(), hz.ravel()]), fmt='v %.3f %.3f %.3f')
                if uv:
                    U, V = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
                    np.savetxt(f, np.column_stack([U.ravel(), V.ravel()]), fmt='vt %.5f %.5f')
                np.savetxt(f, nrm.reshape(-1, 3), fmt='vn %.4f %.4f %.4f')
                ii, jj = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing='ij')
                a, b, c, d = ii * n + jj + 1, ii * n + jj + 2, (ii + 1) * n + jj + 2, (ii + 1) * n + jj + 1
                tris = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
                if uv:
                    for t in tris:
                        f.write('f %d/%d/%d %d/%d/%d %d/%d/%d\n' % (t[0], t[0], t[0], t[1], t[1], t[1], t[2], t[2], t[2]))
                else:
                    for t in tris:
                        f.write('f %d//%d %d//%d %d//%d\n' % (t[0], t[0], t[1], t[1], t[2], t[2]))

        mesh_dir = os.path.join(out_dir, 'terrain', 'meshes')
        write_obj(os.path.join(mesh_dir, 'terrain.obj'), sample(MESH_N), True, 'terrain.mtl')
        write_obj(os.path.join(mesh_dir, 'terrain_collision.obj'), sample(coll_n), False)
        nw = int(round(L / WALL_CELL))
        landc = ndi.zoom(z, nw / R, order=1) > BANK_WALL_Z
        xs = np.linspace(-L / 2, L / 2, nw + 1)
        boxes = []
        for ry, cx in zip(*np.nonzero(landc[:, :-1] != landc[:, 1:])):
            X = xs[cx + 1]
            boxes.append((X, X + WALL_THICK, xs[ry], xs[ry + 1]) if landc[ry, cx + 1] else (X - WALL_THICK, X, xs[ry], xs[ry + 1]))
        for ry, cx in zip(*np.nonzero(landc[:-1, :] != landc[1:, :])):
            Y = xs[ry + 1]
            boxes.append((xs[cx], xs[cx + 1], Y, Y + WALL_THICK) if landc[ry + 1, cx] else (xs[cx], xs[cx + 1], Y - WALL_THICK, Y))
        bx = np.array(boxes)
        x0, x1, y0, y1 = bx.T
        zl, zh = np.full(len(bx), WALL_BOTTOM), np.full(len(bx), WALL_TOP)
        corners = np.stack([np.stack(c, -1) for c in ((x0, y0, zl), (x1, y0, zl), (x1, y1, zl), (x0, y1, zl), (x0, y0, zh), (x1, y0, zh), (x1, y1, zh), (x0, y1, zh))], 1)
        tri = np.array([(0, 2, 1, 1), (0, 3, 2, 1), (4, 5, 6, 2), (4, 6, 7, 2), (0, 1, 5, 3), (0, 5, 4, 3),
                        (3, 7, 6, 4), (3, 6, 2, 4), (0, 4, 7, 5), (0, 7, 3, 5), (1, 2, 6, 6), (1, 6, 5, 6)])
        with open(os.path.join(mesh_dir, 'terrain_walls.obj'), 'w') as f:
            f.write('vn 0 0 -1\nvn 0 0 1\nvn 0 -1 0\nvn 0 1 0\nvn -1 0 0\nvn 1 0 0\n')
            np.savetxt(f, corners.reshape(-1, 3), fmt='v %.3f %.3f %.2f')
            base = (np.arange(len(bx)) * 8 + 1)[:, None, None]
            faces = np.concatenate([base + tri[None, :, :3], np.broadcast_to(tri[None, :, 3:], (len(bx), 12, 1))], axis=2).reshape(-1, 4)
            np.savetxt(f, faces[:, [0, 3, 1, 3, 2, 3]], fmt='f %d//%d %d//%d %d//%d')
        with open(os.path.join(mesh_dir, 'terrain.mtl'), 'w') as f:
            f.write('newmtl marsh\nKa 1 1 1\nKd 1 1 1\nKs 0.02 0.02 0.02\nNs 5\nmap_Kd terrain_tex.jpg\n')
        img8 = (np.flipud(tex_img) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(img8).save(os.path.join(mesh_dir, 'terrain_tex.jpg'), quality=90, subsampling=0)
        Image.fromarray(img8).resize((1024, 1024), Image.LANCZOS).save(os.path.join(out_dir, 'preview.jpg'), quality=88)
        with open(os.path.join(out_dir, 'terrain', 'model.config'), 'w') as f:
            f.write('<?xml version="1.0"?>\n<model><name>marsh_terrain</name><version>1.0</version><sdf version="1.9">model.sdf</sdf></model>\n')
        with open(os.path.join(out_dir, 'terrain', 'model.sdf'), 'w') as f:
            f.write('''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="marsh_terrain">
    <static>true</static>
    <link name="link">
      <collision name="collision"><geometry><mesh><uri>meshes/terrain_collision.obj</uri></mesh></geometry>
        <surface><friction><ode><mu>0.1</mu><mu2>0.1</mu2></ode></friction></surface></collision>
      <collision name="walls"><geometry><mesh><uri>meshes/terrain_walls.obj</uri></mesh></geometry>
        <surface><friction><ode><mu>0.05</mu><mu2>0.05</mu2></ode></friction></surface></collision>
      <visual name="visual">
        <cast_shadows>false</cast_shadows>
        <geometry><mesh><uri>meshes/terrain.obj</uri></mesh></geometry>
      </visual>
    </link>
  </model>
</sdf>
''')

    def bay_side_and_rotate(self, z, tex_img):
        k = int(np.random.default_rng([self.seed, 4242]).integers(4))
        z2 = np.rot90(z, k).copy()
        t2 = np.rot90(tex_img, k, axes=(0, 1)).copy()
        edges = {'south': z2[:8].mean(), 'north': z2[-8:].mean(), 'west': z2[:, :8].mean(), 'east': z2[:, -8:].mean()}
        side = min(edges, key=edges.get)
        return z2, t2, side, k

    def spawn_poses(self, k):
        L, p = self.L, self.p
        bx, by = p['boat_xy_pre']
        c = L / 2.0
        x0, y0 = bx - c, by - c
        yaw = p['boat_heading_pre']
        for _ in range(k):
            x0, y0 = y0, -x0
            yaw -= math.pi / 2
        return {'boat': {'x': round(x0, 2), 'y': round(y0, 2), 'z': 0.16, 'yaw': round(yaw, 3)},
                'drone': {'x': 0.0, 'y': 0.0, 'z': 30.0}}

    def write_world(self, out_dir, side, bay_floor, step):
        p, L = self.p, self.L
        az, el = math.radians(p['sun_azimuth_deg']), math.radians(p['sun_elevation_deg'])
        dirv = (-math.cos(az) * math.cos(el), -math.sin(az) * math.cos(el), -math.sin(el))
        warm = p['sun_warmth']
        diffuse = (1.0, round(lerp(0.99, 0.90, warm), 3), round(lerp(0.98, 0.78, warm), 3))
        sky = (round(lerp(0.50, 0.62, warm), 3), round(lerp(0.68, 0.70, warm), 3), round(lerp(0.88, 0.80, warm), 3))
        h, far, thick = L / 2.0, 4000.0, 0.1
        nq = {'south': 0, 'east': 1, 'north': 2, 'west': 3}[side]
        base = {'west': (-h - far / 2, far / 2, far, 2 * h + far), 'east': (h + far / 2, far / 2, far, 2 * h + far),
                'north': (0.0, h + far / 2, L, far)}
        flats = []
        zc = P0 - 0.03 - thick / 2.0
        for i, (name, (cx, cy, sx, sy)) in enumerate(base.items()):
            for _ in range(nq):
                cx, cy, sx, sy = -cy, cx, sy, sx
            col = self.far_color
            flats.append(f'''        <model name="marsh_far_{name}"><static>true</static><pose>{cx:.1f} {cy:.1f} {zc + i * 0.001:.4f} 0 0 0</pose>
            <link name="link">
                <collision name="c"><geometry><box><size>{sx:.1f} {sy:.1f} {thick}</size></box></geometry></collision>
                <visual name="v"><cast_shadows>false</cast_shadows><geometry><box><size>{sx:.1f} {sy:.1f} {thick}</size></box></geometry>
                    <material><ambient>{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1</ambient><diffuse>{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1</diffuse><specular>0 0 0 1</specular></material></visual>
            </link></model>''')
        fcx, fcy, fsx, fsy = 0.0, -h - far / 2, 2 * far, far
        for _ in range(nq):
            fcx, fcy, fsx, fsy = -fcy, fcx, fsy, fsx
        floor_block = f'''        <model name="sea_floor"><static>true</static><pose>{fcx:.1f} {fcy:.1f} {-bay_floor - 0.1:.2f} 0 0 0</pose>
            <link name="link">
                <collision name="c"><geometry><box><size>{fsx:.0f} {fsy:.0f} 0.2</size></box></geometry></collision>
                <visual name="v"><cast_shadows>false</cast_shadows><geometry><box><size>{fsx:.0f} {fsy:.0f} 0.2</size></box></geometry>
                    <material><ambient>0.10 0.30 0.36 1</ambient><diffuse>0.10 0.30 0.36 1</diffuse><specular>0 0 0 1</specular></material></visual>
            </link></model>'''
        wc = (0.16, 0.46, 0.54)
        water_block = f'''        <model name="water_surface"><static>true</static><link name="link"><visual name="v"><cast_shadows>false</cast_shadows>
            <geometry><plane><normal>0 0 1</normal><size>20000 20000</size></plane></geometry>
            <material><ambient>{wc[0]} {wc[1]} {wc[2]} 1</ambient><diffuse>{wc[0]} {wc[1]} {wc[2]} 1</diffuse><specular>0.3 0.3 0.3 1</specular></material>
            <transparency>0.78</transparency></visual></link></model>'''
        world = f'''<?xml version="1.0" ?>
<sdf version="1.5">
    <world name="marsh">
        <light type="directional" name="sun">
            <cast_shadows>false</cast_shadows>
            <pose>0 0 100 0 0 0</pose>
            <diffuse>{diffuse[0]} {diffuse[1]} {diffuse[2]} 1</diffuse>
            <specular>0.3 0.3 0.3 1</specular>
            <direction>{dirv[0]:.3f} {dirv[1]:.3f} {dirv[2]:.3f}</direction>
        </light>
        <scene>
            <ambient>0.45 0.45 0.45 1</ambient>
            <background>{sky[0]} {sky[1]} {sky[2]} 1</background>
            <shadows>false</shadows>
            <sky></sky>
        </scene>

        <physics name="marsh_physics" type="dart"><max_step_size>{step}</max_step_size><real_time_factor>1.0</real_time_factor></physics>
        <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
        <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
        <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
        <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
        <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"/>
        <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
        <plugin filename="gz-sim-altimeter-system" name="gz::sim::systems::Altimeter"/>

        <plugin filename="wr2_ocean_physics" name="wr2_ocean_physics::Ocean">
            <config>{os.path.join(out_dir, 'sea.yaml')}</config>
        </plugin>
{water_block}

{floor_block}

        <include><uri>file://{os.path.join(out_dir, 'terrain')}</uri><name>marsh_terrain</name><pose>0 0 0 0 0 0</pose></include>
{chr(10).join(flats)}

        <spherical_coordinates>
            <surface_model>EARTH_WGS84</surface_model>
            <world_frame_orientation>ENU</world_frame_orientation>
            <latitude_deg>29.47</latitude_deg>
            <longitude_deg>-90.06</longitude_deg>
            <elevation>0</elevation>
            <heading_deg>0</heading_deg>
        </spherical_coordinates>
    </world>
</sdf>
'''
        with open(os.path.join(out_dir, 'marsh.world'), 'w') as f:
            f.write(world)

    def write_sea(self, out_dir):
        p = self.p
        r = self.rng
        waves = []
        for k in range(int(r.integers(1, 4))):
            waves.append({'amplitude': round(p['wave_amp'] * float(r.uniform(0.4, 1.0)), 4),
                          'wavelength': round(p['wave_len'] * float(r.uniform(0.7, 1.6)), 2),
                          'direction': round((p['wind_dir_deg'] + float(r.uniform(-35, 35))) % 360, 1),
                          'steepness': round(float(r.uniform(0.8, 1.8)), 2)})
        wv = p['wind_speed']
        wd = math.radians(p['wind_dir_deg'])
        lines = ['ramp_up_time: 2.0', 'waves:']
        for w in waves:
            lines.append('  - {amplitude: %s, wavelength: %s, direction: %s, steepness: %s}' % (w['amplitude'], w['wavelength'], w['direction'], w['steepness']))
        lines += ['', 'current:', '  constant: [%.3f, %.3f, 0.0]' % tuple(p['current']), '',
                  'wind:', '  velocity: [%.2f, %.2f, 0.0]' % (wv * math.cos(wd), wv * math.sin(wd)),
                  '  gust_std: %.2f' % (0.15 * wv), '  gust_time_constant: 10.0', '  seed: %d' % (self.seed % 100000), '',
                  'water:', '  density: 1018.0', '  air_density: 1.2', '', 'gravity: 9.81', '']
        with open(os.path.join(out_dir, 'sea.yaml'), 'w') as f:
            f.write('\n'.join(lines))

def deepen(z, d):
    """Lower everything below the waterline by up to d metres (the shallow rim fades in over 0.2 m, so banks stay put but the shelf
    at the water's edge becomes a visible slope)."""
    return (z - d * smoothstep(0.0, 0.2, -z)).astype(np.float32) if d > 0 else z


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=None, help='random if omitted')
    ap.add_argument('--out', default=None, help='default: generated/marsh_<seed>')
    ap.add_argument('--size', type=float, default=300.0, help='side length in metres')
    ap.add_argument('--step', type=float, default=0.002, help='physics step in seconds')
    ap.add_argument('--deepen', type=float, default=0.6, help='extra water depth in metres (0 = the original shallow marsh)')
    a = ap.parse_args(argv)
    seed = a.seed if a.seed is not None else int(np.random.SeedSequence().entropy % 1_000_000)
    out = a.out or os.path.join(os.environ.get('MARSH_GENERATED', os.path.join(os.getcwd(), 'generated')), f'marsh_{seed}')
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    m = Marsh(seed, a.size, RES)
    z = m.build()
    z = deepen(z, a.deepen)
    m.p['bay_floor_at_edge'] += a.deepen
    m.p['deepen'] = a.deepen
    tex = m.make_texture(z, TEX)
    z, tex, side, k = m.bay_side_and_rotate(z, tex)
    s_ = tex.shape[0] // z.shape[0]
    land = z[::32, ::32] > 0.1
    m.far_color = tuple(float(c) for c in np.clip(tex[::32 * s_, ::32 * s_][land].mean(axis=0) * 1.05, 0, 1)) if land.any() else (0.5, 0.5, 0.25)
    m.export(out, z, tex)
    m.write_sea(out)
    m.write_world(out, side, max(0.6, m.p['bay_floor_at_edge']), a.step)
    m.p['bay_side'] = side
    m.p['spawn'] = m.spawn_poses(k)
    with open(os.path.join(out, 'params.json'), 'w') as f:
        json.dump(m.p, f, indent=1)
    print(f'seed {seed} -> {out} (bay on the {side} side)')
    return out

if __name__ == '__main__':
    main()
