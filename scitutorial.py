from math import inf
from numbers import Integral
from re import X
import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from scipy.special import legendre , jv
from scipy.integrate import quad, dblquad , odeint
import time
from scipy.linalg import solve_triangular , eigh_tridiagonal
from scipy.stats import beta , norm , multinomial

def f(x):
    return (x - 3) ** 2 
result = minimize(f, 2)

f = lambda x : (x[0] - 1)**2 + (x[1] - 2.5)**2
con = (
        {'type' : 'ineq' , 'fun' : lambda x : x[0] - 2*x[1]+2 },
        {'type' : 'ineq' , 'fun' : lambda x : -x[0] - 2*x[1]+6 },
        {'type' : 'ineq' , 'fun' : lambda x : -x[0]  +2*x[1]+2 }
        )
        
bnds = ((0,None),(0,None))
res= minimize(f, (2,0), bounds=bnds, constraints=con,)
print(res)

x = np.linspace(0,10,10)
y = x**2 * np.sin(x)
plt.scatter(x,y)

f = interp1d(x,y,kind ="cubic")
x_dense = np.linspace(0,10,100)
y_dense =  f(x_dense)
plt.plot(x_dense, y_dense)


x = np.linspace(0,10,100)
plt.plot(x, legendre(6)(x))
plt.show()


x = np.linspace(0,10,100)
plt.plot(x,jv(3,x))
plt.show()

integrand = lambda x : np.exp(x**2)
integral,Integral_error = quad(integrand ,0,1)
print(integral)

integrand2 = lambda x ,y :np.sin(np.sqrt(x+y))
lwr_y = lambda x : -x
upr_y = lambda x : x**2
integral, integral_error = dblquad(integrand2,0,1,lwr_y,upr_y)
print(integral)

def dvdt(v, t) :
    return 3*v**2 - 2
v0  = 0
t= np.linspace(0,10,100)
sol= odeint(dvdt, v0, t)
plt.plot(t, sol.T[0])
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

def dSdx(S, x):
    y1, y2 = S
    return [
        y1 + y2**2 + 3*x,
        3*y1 + y2**3 - np.cos(x)
    ]
S_0 = [0, 1]
x = np.linspace(0, 1, 100)
sol, info = odeint(dSdx, S_0, x, full_output=1)
y1 = sol[:, 0]
y2 = sol[:, 1]
plt.plot(x, y2, label="y2(x)")
plt.xlabel("x")

plt.ylabel("y2")
plt.legend()
plt.show()

a = np.array([[3,0,0,0],
              [2,1,0,0],
              [1,0,1,0],
              [1,1,1,1]])
b = np.array([4,2,4,2])
x = solve_triangular(a , b,lower=True)
print(x)

d = 3*np.ones(4)
e= -1* np.ones(3)
w, v = eigh_tridiagonal(d,e)
print("Eigenvalues:", w)
 

mean ,var, skew,kurt = beta.stats(a,b,moments='mvsk')
print("Mean:", mean)
print("Variance:", var) 

a , b = 2,3
x = np.linspace(beta.ppf(0.01,a,b), beta.ppf(0.99,a,b),100)
plt.plot(x,beta.pdf(x,a,b))
plt.show()

mu = 1
sigma = 2
mean , var = norm.stats(loc = mu , scale = sigma , moments = 'mv')
x  = np.linspace(norm.ppf(0.01, mu,sigma), norm.ppf(0.99, mu,sigma),100)
plt.plot(x, norm.pdf(x, mu,sigma))
plt.show()

x = np.ones(6)/6
u = multinomial.pmf([6,0,0,0,0,0],6,x)
print(u)