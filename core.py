import numpy as np
import sympy as sp

from scipy.optimize import root

from utils import load_data, _write_header, _write_step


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

    EA = 1.0e5

    E = e.jacobian(q1)
    B = b.jacobian(q1)
    S = np.diag(np.ones(len(mech.zero_strain)) * EA)

    r = (E.T @ S @ e).applyfunc(sp.expand) + (B.T @ lam1).applyfunc(sp.expand)
    return r, b


def get_jacobian(r, b, syms):
    q, lam, alpha = syms
    R = sp.Matrix([r, b])
    q1 = sp.Matrix(q + lam)
    J = R.jacobian(q1)
    return sp.lambdify([q + lam, alpha], J, modules=["numpy"])


def lambdify_equations(r, b, syms):
    q, lam, alpha = syms
    r_fun = sp.lambdify(q + lam + (alpha, ), r)
    b_fun = sp.lambdify(q + lam + (alpha, ), b)
    return r_fun, b_fun


def residual(x, mech, r_fun, b_fun, alpha):
    r = np.zeros_like(x)
    n = mech.points.shape[0]
    r[:n] = r_fun(*x, alpha).T[0]
    r[n:] = b_fun(*x, alpha).T[0]
    return r


def prepare_init(mech):
    lam_init = np.zeros(len(mech.boundary) + len(mech.drive))

    a = np.atan2(*(mech.points[mech.links][mech.drive[0]][0] - 
                mech.points[mech.links][mech.drive[0]][1]))
    x0 = np.hstack((mech.points, lam_init))
    return x0, a


def solver_step(mech, r_fun, b_fun, J_fun, x0, args, method, tol):
    sol = root(lambda x: residual(x, mech, r_fun, b_fun, *args), x0, method=method, tol=tol, 
               jac=lambda x: J_fun(x, *args))
    x = sol.x
    return x


def solve_mechanism(mech, r_fun, b_fun, J_fun, stop_crit, da,
                    output_path: str = "results.dat", **kwargs) -> dict:

    results_q   = []
    results_lam = []

    itr = 0

    x0, a = prepare_init(mech)
    x = x0

    with open(output_path, "w", encoding="utf-8") as f:
        _write_header(f, mech)
        while not stop_crit(x, x0, itr): 
            x = solver_step(mech, r_fun, b_fun, J_fun, x0, (a, ), **kwargs)
            q_sol = x[:len(mech.points // 2)]
            lam_sol = x[len(mech.points // 2):]
            results_q.append(q_sol)
            results_lam.append(lam_sol)

            _write_step(f, itr, a, q_sol, lam_sol)
            x0 = x
            a += da
            itr += 1
            print(f"{itr=:3d} alpha={np.rad2deg(a):7.3f}")

    return {"q": np.array(results_q), "lam": np.array(results_lam)}


def setup_solver(mech):
    q = sp.symbols(" ".join(f"x_{n} y_{n}" for n in mech.point_names))
    alpha = sp.symbols(r"alpha")
    lam = sp.symbols(r" ".join(f"\\lambda_{i+1}" for i in range(len(mech.boundary) + len(mech.drive))))

    syms = (q, lam, alpha)
    
    r, b = get_equations(mech, syms)
    J_fun = get_jacobian(r, b, syms)
    r_fun, b_fun = lambdify_equations(r, b, syms)
    return r_fun, b_fun, J_fun
