import numpy as np
import sympy as sp

from scipy.optimize import root

from utils import parse_mechanism, _write_header, _write_step


def get_strain(i, mech, syms):
    q, _, _ = syms
    links_sym = np.array(q)[mech.links].tolist()
    link = links_sym[i]
    r1 = link[0]
    r2 = link[1]
    r10 = mech.points[mech.links[i]][0]
    r20 = mech.points[mech.links[i]][1]
    L2 = (r2[0] - r1[0])**2 + (r2[1] - r1[1])**2
    L02 = (r20[0] - r10[0])**2 + (r20[1] - r10[1])**2
    return (L2 - L02) / (2 * L02)


def get_constraints(mech, syms):
    q, _, alpha = syms
    links_sym = np.array(q)[mech.links].tolist()
    eps = []
    for i in mech.zero_strain:
        eps.append(get_strain(i, mech, syms))

    bcs = []
    for bc in mech.boundary:
        bcs.append(links_sym[bc[0]][bc[1]][bc[2]] - bc[3])

    drive = ((links_sym[mech.drive[0]][1][0] - links_sym[mech.drive[0]][0][0]) * sp.cos(alpha) - 
             (links_sym[mech.drive[0]][1][1] - links_sym[mech.drive[0]][0][1]) * sp.sin(alpha))
    return eps, bcs, drive


def get_equations(mech, syms):
    q, lam, _ = syms
    eps, bcs, drive = get_constraints(mech, syms)
    e = sp.Matrix([eps]).T
    b = sp.Matrix([bcs + [drive]]).T
    q1 = sp.Matrix(q)
    lam1 = sp.Matrix(lam)

    EA = 1.0e7

    E = e.jacobian(q1)
    B = b.jacobian(q1)
    S = np.diag(np.ones(len(mech.zero_strain)) * EA)

    r = (E.T @ S @ e).applyfunc(sp.expand) + (B.T @ lam1).applyfunc(sp.expand)
    return r, b


def lambdify_equations(r, b, syms):
    q, lam, alpha = syms
    r_fun = sp.lambdify(q + lam + (alpha, ), r)
    b_fun = sp.lambdify(q + lam + (alpha, ), b)
    return r_fun, b_fun


def residual(x, r_fun, b_fun, alpha):
    r = np.zeros_like(x)
    r[:12] = r_fun(*x, alpha).T[0]
    r[12:] = b_fun(*x, alpha).T[0]
    return r


def prepare_init(mech):
    lam_init = np.zeros(len(mech.boundary) + len(mech.drive))

    a = np.atan2(*(mech.points[mech.links][mech.drive[0]][0] - 
                mech.points[mech.links][mech.drive[0]][1]))
    x0 = np.hstack((mech.points, lam_init))
    return x0, a


def solver_step(r_fun, b_fun, x0, args, method, tol):
    sol = root(lambda x: residual(x, r_fun, b_fun, *args), x0, method=method, tol=tol)
    x = sol.x
    return x


def solve_mechanism(mech, output_path: str = "results.txt") -> dict:

    results_q   = []
    results_lam = []
    betas = []

    itr = 0
    beta = 0.0

    x0, a = prepare_init(mech)

    with open(output_path, "w", encoding="utf-8") as f:
        _write_header(f, mech)
        while beta < beta_end and a < a_end and itr < maxiter: 
            x = solver_step(r_fun, b_fun, x0, (a, ), method, tol)
            q_sol = x[:len(mech.points // 2)]
            lam_sol = x[len(mech.points // 2):]
            results_q.append(q_sol)
            results_lam.append(lam_sol)

            _write_step(f, itr, a, q_sol, lam_sol)
            x0 = x
            a += da
            itr += 1
            betas.append(beta)
            print(f"{itr=:3d} alpha={np.rad2deg(a):7.3f} {beta=:7.3f}")

    return {"q": results_q, "lam": results_lam}


if __name__ == "__main__":
    a_end = np.deg2rad(130.0)
    beta_end = 87.0

    method = "krylov"
    tol = 1e-9
    da = np.deg2rad(1.0)
    maxiter = 200

    mech = parse_mechanism('2d_plane_MLG.dat')

    q = sp.symbols(" ".join(f"x_{n} y_{n}" for n in mech.point_names))
    alpha = sp.symbols(r"alpha")
    lam = sp.symbols(r" ".join(f"\\lambda_{i+1}" for i in range(len(mech.boundary) + len(mech.drive))))

    syms = (q, lam, alpha)
    
    r, b = get_equations(mech, syms)
    r_fun, b_fun = lambdify_equations(r, b, syms)
    results = solve_mechanism(mech)