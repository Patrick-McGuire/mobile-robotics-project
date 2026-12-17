import math
import numpy as np
import matplotlib.pyplot as plt

def nearest_edges(points, A, D, len2):
    """points = (N, 2); returns (N,) index of each point's closest edge."""
    V = points[:, None, :] - A[None, :, :]
    t = np.clip(np.einsum("nkj,kj->nk", V, D) / len2, 0.0, 1.0)
    closest = A[None] + t[..., None] * D[None]
    d2 = np.sum((points[:, None, :] - closest) ** 2, axis=2)
    return np.argmin(d2, axis=1)    




def perp_dist(A,B,P):
    dx = B[0]-A[0] 
    dy= B[1]=A[1]
    return abs(np.cross(B-A, P-A)) / math.hypot(dx, dy)



def process_model(P, u, dt, k_v, k_w, rng, sigma_v, sigma_w):
    v = k_v * u[0] + rng.normal(0, sigma_v)
    w = k_w * u[1] + rng.normal(0, sigma_w)
    x = P[0] + v * math.cos(P[2]) * dt
    y = P[1] + v * math.sin(P[2]) * dt
    theta = math.remainder(P[2] + w * dt, 2 * math.pi)
    return [x, y, theta]  

def likelihood(A, B,position,yaw,position_sigma, yaw_sigma):
    edge_angle = math.atan2(B[1] - A[1], B[0] - A[0])

    D = B-A
    t = np.dot(position - A, D) / np.dot(D, D) 
    projection = A + t * D
    t = np.clip(t, 0.0, 1.0) 

    distance_from_line = np.linalg(position-projection)

    prob_x =   np.exp((-(position[0]-projection[0])**2/(2*position_sigma**2)))
    prob_y =   np.exp((-(position[1]-projection[1])**2/(2*position_sigma**2)))
    dtheta = (yaw - edge_angle + np.pi / 2) % np.pi - np.pi / 2
    prob_yaw = np.exp(-dtheta**2 / (2 * yaw_sigma**2))

    total_prob = prob_x *prob_y *prob_yaw
    return total_prob

def log_likelihood_all(position, yaw, position_sigma, yaw_sigma, A, D, len2, edge_angle):
    V = position - A
    t = np.clip(np.einsum("ij,ij->i", V, D) / len2, 0.0, 1.0)
    closest = A + t[:, None] * D
    d2 = np.sum((position - closest) ** 2, axis=1)
    dtheta = (yaw - edge_angle + np.pi / 2) % np.pi - np.pi / 2
    return -d2 / (2 * position_sigma**2) - dtheta**2 / (2 * yaw_sigma**2)

def vectorized_likelihood_yaw_only(Xt,yaw, yaw_sigma):
    dyaw = (yaw - Xt[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return (math.sqrt(2*math.pi)*yaw_sigma)**-1 * np.exp(-((dyaw)**2 )/(2*yaw_sigma**2))

def particle_propagation(Xt, ut, dt, k_v, k_w, rng, sigma_v, sigma_w):
    X_t1 = []
    for i in range(len(Xt)):
        moved_particle = process_model(Xt[i], ut, dt, k_v, k_w, rng, sigma_v, sigma_w)
        X_t1.append(moved_particle)
    return np.array(X_t1)

rng = np.random.default_rng()
def particle_filter_update(Xt,zt,sigma_position, sigma_yaw):
    dx = Xt[:,0]-zt[0]
    dy = Xt[:,1]-zt[1]
    dyaw = (Xt[:, 2] - zt[2] + np.pi) % (2 * np.pi) - np.pi

    log_w = -(dx**2 + dy**2) / (2 * sigma_position**2) - dyaw**2 / (2 * sigma_yaw**2)
    w = np.exp(log_w - log_w.max())         
    w /= w.sum()

    index = rng.choice(len(Xt), size=len(Xt), replace=True, p=w)
    return Xt[index]


def nearest_edges_yaw_only(points, A, D, len2):
    """points = (N, 2); returns (index, squared distance) of each point's closest edge."""
    V = points[:, None, :] - A[None, :, :]
    t = np.clip(np.einsum("nkj,kj->nk", V, D) / len2, 0.0, 1.0)
    closest = A[None] + t[..., None] * D[None]
    d2 = np.sum((points[:, None, :] - closest) ** 2, axis=2)
    idx = np.argmin(d2, axis=1)
    return idx, d2[np.arange(len(points)), idx]  

def channel_weight(squared_distances, band=2.5, sigma_out=1.0, hard_limit=10.0):
    """Full weight within `band` m of a centreline, falling off beyond it, zero past `hard_limit`."""
    d = np.sqrt(squared_distances)
    excess = np.maximum(0.0, d - band)
    w = np.exp(-excess**2 / (2 * sigma_out**2))
    w[d > hard_limit] = 0.0
    return w


def particle_filter_update_yaw_only(Xt, zt, sigma_yaw, rng,A,D, len2,edge_angle):

    yaw_similarity_weights = vectorized_likelihood_yaw_only(Xt,zt, sigma_yaw)
  
    idx, squared_distances = nearest_edges_yaw_only(Xt[:,:2],A,D,len2)

    g_sigma=2
    distance_from_edge_weight = channel_weight(squared_distances)

    dedge = (zt - edge_angle[idx] + np.pi / 2) % np.pi - np.pi / 2
    edge_alignment_weight = np.exp(-dedge**2 / (2 * (2 * sigma_yaw)**2))

    weights = yaw_similarity_weights * distance_from_edge_weight * edge_alignment_weight


    weights = weights / weights.sum()
    
    index= np.random.choice(len(Xt), len(Xt),replace=True, p=weights)
    return Xt[index]






