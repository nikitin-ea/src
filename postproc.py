import numpy as np

import matplotlib.pyplot as plt
import matplotlib.animation as animation


def plot_init_state(ax, mech):
    lines = []
    for link in mech.links:
        line, = ax.plot(mech.points[link].T[0], mech.points[link].T[1], "-or", mfc="w")
        lines.append(line)

    ax.set_aspect("equal")
    return lines
    
    
def plot_inter_state(ax, mech, sol):
    lines = []
    for link in mech.links:
        line, = ax.plot(sol[link.T[0]], sol[link.T[1]], "bo-", lw=1.0)
        lines.append(line)
    ax.set_aspect("equal")
    return lines

def get_mechanism_bounding_box(sol_total: np.ndarray, margin: float = 0.05):
    """
    Calculate a bounding box that contains all mechanism states.
    
    Parameters
    ----------
    sol_total  : array of shape (n_frames, n_dof)
              columns = [xA, yA, xB, yB, ..., xF, yF]
    margin  : fractional padding added on each side (0.05 = 5%)
    
    Returns
    -------
    (x_min, x_max, y_min, y_max) : floats, ready to pass to ax.set_xlim / ylim
    """
    x_coords = sol_total[:, 0::2]  # columns 0, 2, 4, 6, 8, 10
    y_coords = sol_total[:, 1::2]  # columns 1, 3, 5, 7, 9, 11

    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()

    x_pad = (x_max - x_min) * margin
    y_pad = (y_max - y_min) * margin

    return x_min - x_pad, x_max + x_pad, y_min - y_pad, y_max + y_pad
    
    
def save_anim_gif(filepath, mech, sol_total, init=False, 
                  fps=15, writer='pillow'):
    size = sol_total.shape[0]
    
    x_min, x_max, y_min, y_max = get_mechanism_bounding_box(sol_total)
    
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(9, 4))
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    
    if init:
        plot_init_state(ax, mech)
        
    lines = plot_inter_state(ax, mech, sol_total[-1])

    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$, мм")
    ax.set_ylabel(r"$y$, мм")

    fig.tight_layout()

    def update_plot(i):
        for j, link in enumerate(mech.links):
            lines[j].set_xdata(sol_total[i][link.T[0]])
            lines[j].set_ydata(sol_total[i][link.T[1]])
            
    ani = animation.FuncAnimation(fig, 
                                  update_plot, 
                                  frames=size-1)
    ani.save(filepath, writer=writer, fps=fps)