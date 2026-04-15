import numpy as np
import matplotlib.pyplot as plt

from postproc import plot_init_state
from utils import load_data

def objective(x, filepath, main, update, full=False):
    update(filepath, x)
    eta, s, F, beta, en_err = main(filepath)
    if eta == np.nan or eta == np.inf or eta == -np.inf or eta < 0.0 or eta > 1.0:
        eta = 0.0
    if full:
        return -eta, s, F, beta, en_err 
    else:
        return -eta


def lin(pt1, pt2, mech):
    x1, y1 = mech.get_pt_by_name(pt1)
    x2, y2 = mech.get_pt_by_name(pt2)
    k = (y2 - y1) / (x2 - x1)
    b = y1 - k * x1
    return k, b

def dist(pt1, pt2, pt3, mech):
    k, b = lin(pt1, pt2, mech)
    x0, y0 = mech.get_pt_by_name(pt3)
    return -(k * x0 - y0 + b) / np.sqrt(k**2 + 1)


def constraint1(x, filepath):
    mech = load_data(filepath)
    return dist('A', 'B', 'O', mech)


def constraint2(x, filepath):
    mech = load_data(filepath)
    return dist('A', 'B', 'C', mech)


def constraint3(x, filepath, main, update):
    eta, s, F, beta, en_err = objective(x, filepath, main, update, full=True)
    return np.min(s)


def constraint4(x, filepath, main, update):
    eta, s, F, beta, en_err = objective(x, filepath, main, update, full=True)
    mech = load_data(filepath)
    return np.linalg.norm(mech.get_pt_by_name('A') - mech.get_pt_by_name('B')) - np.max(s)


def constraint5(x, filepath):
    mech = load_data(filepath)
    return np.linalg.norm(mech.get_pt_by_name('O') - mech.get_pt_by_name('A'))


def constraint6(x, filepath):
    mech = load_data(filepath)
    return dist('C', 'D', 'B', mech)


def callback_de(intermediate_result):
    fun = intermediate_result.fun
    nfev = intermediate_result.nfev
    nit = intermediate_result.nit
    if nit == 1:
        print(f"| niter | f evals |   obj func   |")
        print( "|-------|---------|--------------|")
    
    #maxcv = intermediate_result.maxcv
    print(f"| {nit:5d} | {nfev:7d} | {fun: 10.5E} |")


class LivePlotter:
    def __init__(self, filepath):
        self.best_values = []
        self.generations = []
        self.filepath = filepath
        
        plt.ion()  # Interactive mode ON
        self.fig, self.ax = plt.subplots(ncols=2, nrows=2, figsize=(10, 8))
        
        self.line, = self.ax[0,0].plot([], [], 'b-o', markersize=4, linewidth=1.5)
        self.best_point, = self.ax[0,0].plot([], [], 'r*', markersize=15)
        
        self.ax[0,0].set_xlabel('Поколение')
        self.ax[0,0].set_ylabel('Значение целевой функции')
        self.ax[0,0].set_title('История сходимости процедуры оптимизации', fontsize=11)
        self.ax[0,0].grid(True, alpha=0.3)

        mech = load_data(self.filepath)

        self.links = plot_init_state(self.ax[0,1], mech, ls="-", marker="o", ms=2, c="k", lw=0.8, alpha=1.0)
        self.ax[0,1].set_xlabel("$x$, мм")
        self.ax[0,1].set_ylabel("$y$, мм")
        self.ax[0,1].set_title('Вид в плоскости механизма', fontsize=11)

        self.curve, = self.ax[1,0].plot([], [], '-k')
        self.ax[1,0].set_xlabel("$s$, мм")
        self.ax[1,0].set_ylabel("$F_{AB}$, кг")
        self.ax[1,0].set_title('Нагрузочная характеристика подъемника', fontsize=11)
        self.ax[1,0].grid(True, alpha=0.3)

        self.strokes, = self.ax[1,1].plot([], [], '-k')
        self.ax[1,1].set_xlabel(r"$\beta$, $^\circ$")
        self.ax[1,1].set_ylabel("$s$, мм")
        self.ax[1,1].set_title('Ход подъемника (угол уборки)', fontsize=11)
        self.ax[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    def callback(self, intermediate_result, filepath, main, update):
        """Called by DE after each generation."""
        xk = intermediate_result.x
        current_best, s, F, beta, en_err = objective(xk, filepath, main, update, full=True)  # evaluate best solution so far
        self.best_values.append(current_best)
        self.generations.append(len(self.generations) + 1)
        
        # Update plot data
        self.line.set_data(self.generations, self.best_values)
        self.best_point.set_data([self.generations[-1]], [self.best_values[-1]])

        mech = load_data(filepath)
        self.ax[0,1].clear()
        self.ax[0,1].set_title('Вид в плоскости механизма', fontsize=11)
        self.links = plot_init_state(self.ax[0,1], mech, ls="-", marker="o", ms=2, c="k", lw=0.8, alpha=1.0)

        self.curve.set_data(s, F)
        self.strokes.set_data(beta, s)
        self.ax[1,0].set_title(rf'Нагрузочная характеристика подъемника: $\eta_п = {-current_best:5.3f}$, $\varepsilon_{{эн}} = {en_err:5.3f}$%', 
                               wrap=True, fontsize=11)

        self.ax[0,0].relim()
        self.ax[0,0].autoscale_view()
        self.ax[1,0].relim()
        self.ax[1,0].autoscale_view()
        self.ax[0,1].relim()
        self.ax[0,1].autoscale_view()
        self.ax[1,1].relim()
        self.ax[1,1].autoscale_view()

        # Refresh
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
        print(f"Iter {self.generations[-1]:4d} | Best: {current_best:.6f} | "
              #f"Constr viol: {intermediate_result.maxcv:.6f}\n"
              f"c1={constraint1(xk, filepath):.6f} | "
              f"c2={constraint2(xk, filepath):.6f} | "
              f"c3={constraint3(xk, filepath, main, update):.6f} | "
              f"c4={constraint4(xk, filepath, main, update):.6f} | "
              f"c5={constraint5(xk, filepath):.6f} | "
              f"c6={constraint6(xk, filepath):.6f} "
              f"\nx=[{' '.join(f'{x:.2f}' for x in xk.tolist())}]")
        
        return False
