import numpy as np

def get_length(coords):
    x1, y1, x2, y2 = coords.flatten()
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)


def get_K_local(link_id, mech):
    EA = 1.0e7
    L = get_length(mech.actual_points[mech.links[link_id]])
    return EA / L * np.array([[1, -1], [-1, 1]])


def get_T(link_id, mech):
    coords = mech.actual_points[mech.links[link_id]]
    x1, y1, x2, y2 = coords.flatten()
    L = get_length(coords)
    c = (x2 - x1) / L
    s = (y2 - y1) / L
    return np.array([[c, s, 0, 0], [0, 0, c, s]])


def get_K_global(link_id, mech):
    K = get_K_local(link_id, mech)
    T = get_T(link_id, mech)
    return T.T @ K @ T


def assemble(mech):
    N = mech.actual_points.shape[0]
    K_mech = np.zeros((N, N))
    for link_id, _ in enumerate(mech.links):
        K_link = get_K_global(link_id, mech)
        for i in range(4):
            el_i = mech.links[link_id].flatten()[i]
            for j in range(4):
                el_j = mech.links[link_id].flatten()[j]
                K_mech[el_i, el_j] += K_link[i, j]
    return K_mech


def get_F_mech(mech, loaded_points):
    N = mech.actual_points.shape[0]
    F_mech = np.zeros((N, ))
    for point in loaded_points:
        idx = mech.point_names.index(point['name'])
        if point['dof'] == 'X':
            F_mech[2 * idx] = point['load']
        elif point['dof'] == 'Y':
            F_mech[2 * idx + 1] = point['load']
    return F_mech


def apply_bc(K_mech, F_mech, mech):
    to_del = []

    for bc in mech.boundary:
        link_id = int(bc[0])
        pt_id = int(bc[1])
        dof = int(bc[2])
        to_del.append(mech.links[link_id, pt_id, dof])

    K1 = np.delete(K_mech, to_del, axis=0)
    return np.delete(K1, to_del, axis=1), np.delete(F_mech, to_del)


def solve_fem(mech, loaded_points):
    K_mech = assemble(mech)
    F_mech = get_F_mech(mech, loaded_points)
    K_mech, F_mech = apply_bc(K_mech, F_mech, mech)
    N = mech.actual_points.shape[0]

    d = np.linalg.solve(K_mech, F_mech)

    all_idx = np.arange(N)
    to_del = []

    for bc in mech.boundary:
        link_id = int(bc[0])
        pt_id = int(bc[1])
        dof = int(bc[2])
        to_del.append(mech.links[link_id, pt_id, dof])

    d_idx = np.delete(all_idx, to_del)
    d_all = np.zeros((N, ))
    d_all[d_idx] = d
    return d_all


def get_normal_force(d_all, mech, link_ids, dir=0):
    normal_forces = []
    for link_id in link_ids:
        K = get_K_local(link_id, mech)
        T = get_T(link_id, mech)
        N = K @ T @ d_all[mech.links[link_id]].flatten()
        normal_forces.append([link_id, N[dir]])
    return normal_forces