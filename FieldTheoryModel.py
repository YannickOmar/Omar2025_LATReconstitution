"""
Script to LAT condensation dynamics with field-dependent diffusion coefficient
# Author: Yannick Omar
# Date: October 2025
"""

import numpy as np
import dedalus.public as d3
from dedalus.core import arithmetic 
import dedalus.core as d3c
import logging
logger = logging.getLogger(__name__)

# ------------------------- Problem Parameters ------------------------- 
# Parameters
ell = 0.5E3         # domain length
Nx = 50            # number of basis functions along x
Ny = Nx             # number of basis functions along y   

stop_sim_time = 8E2 # simulation time
delta_m0 = 1E-1     # initial condition perturbation amplitude
nubar = 3           # average number of bodns per LAT
phi_th = 2.0        # thresold bond density 
LInit = 3.0         # LAT density in homogeneous state
LBar = 3.0          # reference density in free energy 
rDelta = 0.05       # ratio of min to max diffusion coefficient
omega = 20          # width of transition region of D(L)

# non-dimensional reaction diffusion parameters
tau_1 = 0.0001      # forward reaction rate
tau_m1 = tau_1/10   # backward reaction rate

# non-dimension flux parameters
delta1 = -1 #0.5/phi_th
gamma1 = -2 #-0.9 * np.sqrt( 8/(1-delta1 * phi_th/2) )

# computational parameters
dtype = np.float64      # data type
init_timestep = 1E-1    # initial timestep
dealias = 5/2           # dealiasing factor
timestepper = d3.CNAB2  # timestepper

#------------------------- assertions -------------------------
assert gamma1 < np.sqrt( 4*(2-delta1*phi_th)/phi_th )
assert gamma1 > -np.sqrt( 4*(2-delta1*phi_th)/phi_th )
assert delta1 < 2/phi_th
assert delta1 > -2/(nubar - phi_th)
assert nubar <= 4
assert (Nx % 2 == 0)

# ------------------------- initializations -------------------------
# Bases
coords = d3.CartesianCoordinates('x', 'y')
dist = d3.Distributor(coords, dtype=dtype)
xbasis = d3.RealFourier(coords['x'], size=Nx, bounds=(0, ell), dealias=dealias)
ybasis = d3.RealFourier(coords['y'], size=Ny, bounds=(0, ell), dealias=dealias) 

# Bond density and LAT density fields 
phi = dist.Field(name='phi', bases=(xbasis,ybasis))
L = dist.Field(name='L', bases=(xbasis,ybasis))

# Laplacian and gradient lambda functions
lap = lambda A: d3.Laplacian(A)
grad = lambda A: d3.grad(A)

# Diffusion coefficient and flux lambda functions
Dfun = lambda tL, tphi: 1.0 - (1-rDelta)/4.0 * (1 + np.tanh( omega * ( tL - LBar )/LBar)) * ( 1 + np.tanh( omega * ( tphi-phi_th/2 )/(phi_th/2) ))
mflux = lambda tL,tphi: Dfun(tL,tphi) * grad( -(tphi - phi_th/2 )*(tL-LBar) + gamma1*(tphi - phi_th/2)*(tL-LBar)**2 + (delta1 * (tphi - phi_th/2) + 1)*(tL-LBar)**3 - lap(tL) )

# problem set-up
problem = d3.IVP([phi, L], namespace=locals()) 
problem.add_equation("dt(L) = div(mflux(L, phi))") #
problem.add_equation("dt(phi) = 1/L * grad(phi)@mflux(L,phi) + tau_1 * (nubar/2 - phi)**2*L - tau_m1 * phi")

# Solver
solver = problem.build_solver(timestepper)
solver.stop_sim_time = stop_sim_time

# Initial conditions
phi['g'] = 0
L['g'] = LInit + delta_m0*(0.5 - np.random.rand(Nx,Ny)) 

# Analysis
dirname = "Output"
# save 101 frames 
snapshots = solver.evaluator.add_file_handler(dirname.replace(".", ""), sim_dt=stop_sim_time/100, max_writes=101)
# store phi and L fields
snapshots.add_task(phi, layout='g', name='phi')
snapshots.add_task(L, layout='g', name='L')

# --------------------------- run simulation -------------------------
c_timestep = init_timestep
tstep_factor = 1E-5
try:
    logger.info('Starting main loop')
    while solver.proceed:
        solver.step(c_timestep)
        
        if solver.iteration > 1: # doing it this way because L has the wrong size before first solve somehow
            L_prev = np.copy(L_curr)
            phi_prev = np.copy(phi_curr)

        L_curr = np.copy(L['g'])
        phi_curr = np.copy(phi['g'])

        # adjust timestep size depending on changes in L and phi
        if solver.iteration > 2:
            if np.shape(L_curr) == np.shape(L_prev): # there is a bug (?) that originates from aliasing that makes L_curr and L_prev differenly sized
                tstep_factor = np.max([np.linalg.norm(np.divide( L_curr - L_prev, L_prev), 'fro')/(Nx * Ny), 1E-1 * np.linalg.norm(np.divide( phi_curr - phi_prev, phi_prev), 'fro')/(Nx * Ny)])

        if ((tstep_factor > 1E-4) and (c_timestep >= 1E-12)): 
            c_timestep /= 1.2
        elif tstep_factor < 1E-6:
            c_timestep *= 1.2

        # print output
        if (solver.iteration-1) % 100 == 0:
            Dcurr = Dfun(L_curr, phi_curr)
            print("min(D) : %2.5e, max(D) : %2.5e" % (np.min(Dcurr), np.max(Dcurr))) 
            print("min(phi) : %2.5e, max(phi) : %2.5e" % (np.min(phi_curr), np.max(phi_curr))) 
            logger.info('Iteration=%i, Time=%e, dt=%e' %(solver.iteration, solver.sim_time, c_timestep))
except:
    logger.error('Exception raised, triggering end of main loop.')
    raise
finally:
    solver.log_stats()

