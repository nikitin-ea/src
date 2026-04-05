import numpy as np
import matplotlib.pyplot as plt


from core import setup_solver, solve_mechanism
from utils import load_data
from postproc import save_anim_gif, plot_inter_state


def main():
    a_end = np.deg2rad(130.0)
    beta_end = np.deg2rad(87.0)

    method = "krylov"
    tol = 1e-9
    da = np.deg2rad(1.0)
    maxiter = 200

    mech = load_data('2d_plane_MLG.dat')
    r_fun, b_fun = setup_solver(mech)
    
    def stop_crit(x0, x, itr):
        a = np.atan2(*(x[mech.links][mech.drive[0]][0] - 
                       x[mech.links][mech.drive[0]][1]))
        beta = -np.atan2(*(x[mech.links][5][1] - x[mech.links][5][0]))
        print(f"alpha={np.rad2deg(a): 5.2f} beta={np.rad2deg(beta): 5.2f}")
        return ((a > a_end) or (beta > beta_end)) or (itr > maxiter)
    
    results = solve_mechanism(mech, r_fun, b_fun, stop_crit, da,
                              "results.txt", tol=tol, method=method)
    
    save_anim_gif("animation.gif", mech, results["q"])



if __name__ == "__main__":
    main()