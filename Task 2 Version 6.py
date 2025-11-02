import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('TkAgg')  # or 'QtAgg', 'Agg' (non-interactive)


########## Parameters ###########

# CONSTANTS
gamma = 1.4
p_a = 101325 # ambient Pa
p_e = 2 * p_a
mach_e = 2.0
height = 1


# USER DEFINED PARAMETERS #

N_C = int(input("ENTER NUMBER OF CHARACTERISTICS: "))
height = int(input("Enter the height of the wall [units]: "))
resolution = 100


######################### HELPER FUNCTIONS #########################
# Calculate Prandlt-Meyer angle in Rad
def get_nu(gamma,M):
    return np.sqrt((gamma + 1)/(gamma - 1)) * np.arctan( np.sqrt(((gamma - 1) / (gamma + 1)) * (M ** 2 - 1))) - np.arctan(np.sqrt(M ** 2 - 1))

def get_p_total(gamma,p_static,M):
    return p_static*(1+((gamma - 1) / 2)* M**2)**(gamma/(gamma-1))

# return static pressure from Mach number and Ptotal with isentropic rel.:
def get_M_from_p(gamma,p_static,p_total):
    return np.sqrt((2/(gamma - 1))*((p_total/p_static)**((gamma - 1)/ gamma) -1))


def get_p_from_M(gamma,M,p_total):
    return p_total* (1 + ((gamma - 1) / 2) * M**2)**(-gamma/(gamma - 1))


# calculate derivative of Prandlt-Meyer Function
def dnu_dM(gamma, M):
    return ((1/ (1 + (( gamma - 1) / (gamma + 1) ) * (M **2 -1) ) ) - 1 / ( M**2 )) * M/np.sqrt(M**2 - 1)

# calculate mach numerically using newton method.
def get_M_numerically(gamma,nu,M_0):
    M = M_0
    e = 1.0
    while e > 1e-10:
        f = get_nu(gamma, M) - nu
        df = dnu_dM(gamma, M)
        M_new = M - f / df
        e = abs(M_new - M)
        M = M_new
    return M

def get_intersection_coordinates( deriv1 , deriv2 , x1 , y1 , x2 , y2 ) : # returns x,y of an intersection
    return ( deriv1 * x1 - deriv2 * x2 - y1 + y2 ) /( deriv1 - deriv2 ) ,\
        ( deriv2 *( - y1 + x1 * deriv1 - x2 * deriv1 )+ y2 * deriv1 ) /( deriv1 - deriv2 )


def data_on_char ( res , points , phi , nu , M , mu , p , x , y , x0 , y0 , points_char ) :
# Add extra data points on the characteristic line ( for visualisation purposes ).
    points_temp = np.zeros (( res , len ( points [0]) ) )
    points_temp [: , :] = np.array ([[ phi , nu , M , mu , p , x , y ]])
    points_temp [: , -2] = np.linspace ( x0 , x , res )
    points_temp [: , -1] = np.linspace ( y0 , y , res )
    return np.vstack (( points_char , points_temp ) )

#########################################################################3#########################
# Flow is isentropic so p_total will remain constant
p_total = get_p_total(gamma,p_e,mach_e)



# Properties of inlet: upstream of AB
phi_e = 0.0
nu_1 = get_nu(gamma,mach_e)
mu_1 = np.arcsin(1/mach_e)




# Properties of ACD (uniform region, used fr expansion fan computation)
p_2 = p_a
M_2 = get_M_from_p(gamma,p_static=p_2,p_total=p_total)
nu_2 = get_nu(gamma,M_2)
mu_2 = np.arcsin(1/M_2)
phi_a = nu_2 - nu_1 + phi_e


# Expansion Fan ABC: V- is computed
V_minus = nu_1 + phi_e
fan = np.array([[phi_e, nu_1, mach_e, mu_1, p_e, V_minus]])

# create the characteristic step changes
for i in range(1,N_C):
    phi = (phi_a - phi_e)* i/(N_C - 1) + phi_e
    nu = nu_1 - phi_e + phi
    M = get_M_numerically(gamma,nu,mach_e)
    mu = np.arcsin(1/M)
    p = get_p_from_M(gamma,M,p_total=p_total)
    V_minus = nu + phi
    fan = np.vstack((fan, np.array([[phi,nu, M, mu, p, V_minus]])))

# Initialise arrays and figure
points = np.array ([[ np.nan ]*7]) # Structure : [phi , nu , M, mu , p, x, y]
points_char = np.array ([[ np.nan ]*7]) # Dummy , is used to make extra data points for the characteristic lines
lines_char = np.array ([[ np.nan ]*10]) # Dummy : [phi , nu , M, mu , p, x0 , y0 , x1 , y1 , gamma ]. 0 = gamma - , 1 = gamma +
fig1 = plt.figure ()
ax1 = fig1.add_subplot ()


# --- FIRST WAVE INTERACTION : BCE ---
# i are inbound - characteristics, j's are outbound + chars
step = 0
for j in range ( N_C ):
    for i in range (j , N_C ) :

        # Calculate the properties
        if i == j : # These are the points on the symmetry axis: start of NEW j's
            phi = 0
            nu = fan [i , 5] # nu = V_minus (i)
            V_plus = nu - phi  # Riemann Inveriant for Gamma+ char: only recalculate when j changes

        else:
            phi = (fan[i, 5] - V_plus) / 2 #Can only happen after if has already executed so no need to calculate V_plus outside
            nu = (fan[i, 5] + V_plus) / 2

        M = get_M_numerically(gamma,nu,M_0=mach_e)
        mu = np.arcsin(1 / M)
        p = get_p_from_M(gamma,M,p_total=p_total)

        # Find the location (x,y)

        if j == 0:
            deriv_minus = np.tan(fan[i, 0] - fan[i, 3])  # Take the already defined char

            if i == 0:  #location of intersection of chars with centerline
                y = height / 2
                x = (y - height) / deriv_minus

            else: #location not in centerline
                deriv_plus = np.tan(phi + mu)
                xi, yi, xj, yj = 0, height, points[-1, 5], points[-1, 6]
                x, y = get_intersection_coordinates(deriv_minus, deriv_plus, xi, yi, xj, yj)
                lines_char = np.vstack((lines_char, [phi, nu, M, mu, p,
                                                 points[-1, 5], points[-1, 6], x, y, 1]))

            # Store positions
            points_char = data_on_char(resolution, points, phi, nu, M, mu, p, x, y,0, height, points_char)
            lines_char = np.vstack((lines_char, [phi, nu, M, mu, p, 0, height, x, y, 0]))


        else:  # j not equal to 0: calculated points
            deriv_minus = np.tan(phi - mu)  # calculate the characteristic

            if i == j:  # at the symmetry line.
                y = height / 2
                x = points[-(N_C - j), 5] + (y - points[-(N_C - j), 6]) / deriv_minus

            else:
                deriv_plus = np.tan(phi + mu)
                xi, yi, xj, yj = points[-(N_C - j), 5], points[-(N_C - j),6], points[-1, 5], points[-1, 6]
                x, y = get_intersection_coordinates(deriv_minus, deriv_plus, xi, yi, xj, yj)
                lines_char = np.vstack((lines_char, [phi, nu, M, mu, p,points[-1, 5], points[-1, 6], x, y, 1]))

            lines_char = np.vstack((lines_char, [phi, nu, M, mu, p, points[-(N_C - j), 5], points[-(N_C - j), 6], x, y, 0]))

        # Add points to the list
        points = np.vstack((points, np.array([[phi, nu, M, mu, p, x, y]])))

    if step == 0:
        points = points[1:]  # Remove dummy that was added at the start
        points_char = points_char[1:]
        lines_char = lines_char[1:]
    step += 1





# SECTION  DFG:  wave interaction 2
# j are the inbound Gamma+ characteristics , i's are the outbound Gamma -
for i in range ( N_C ):
    for j in range (i , N_C ):

        # Calculate the values
        V_plus = fan [j , 1] - ( - fan [j , 0]) # phi = - phi

        if i == j : # jet boundary .Start of a new i.
            nu = nu_2 # CONSTANT
            phi = nu - V_plus
            V_minus = nu + phi

        else:
            phi = ( V_minus - V_plus ) /2
            nu = ( V_minus + V_plus ) /2

        M = get_M_numerically(gamma,nu,mach_e)
        mu = np . arcsin (1/ M)
        p = get_p_from_M( gamma,M,p_total)



        # Calculate the location
        if i == 0: # first row of points uses the known characteristics
            idx = -1 -sum ( range ( N_C - j ) ) -j # Index of the point from the previous non - simple region
            deriv_plus = np . tan ( points [ idx , 0]+ points [ idx , 3]) # phi and mu are the same on both points

            if j == 0: # At jet boundary , no gamma - available . This if - condition corresponds to one point only .
                deriv_minus = np . tan ( fan [ -1 , 0]) # Initial slope of jet boundary ( call deriv_minus for convenience )
                xi , yi , xj , yj = 0 , height , points [ idx , 5] , points [ idx , 6]

            else :
                deriv_minus = np . tan ( phi - mu )
                xi , yi , xj , yj = points [ -1 , 5] , points [ -1 , 6] , points [ idx ,5] , points [ idx , 6]

            x , y = get_intersection_coordinates( deriv_minus , deriv_plus , xi , yi , xj , yj )

            if j == 0: # jet boundary has a different colour
                ax1 . plot ([0 , x ] , [height , y] , c ='k', linestyle ='--') # plotting jet boundary

                # Add points on the characteristics
                points_char = data_on_char ( resolution , points , phi , nu , M , mu , p , x, y , 0 , height , points_char )

            else:
                lines_char = np . vstack (( lines_char , [ phi , nu , M , mu , p , points [ -1 , 5] , points [ -1 , 6] , x , y , 0]) )

            # Add points on the characteristics
            points_char = data_on_char ( resolution , points , phi , nu , M , mu , p , x , y , points [ idx , 5] , points [ idx , 6] , points_char )
            lines_char = np . vstack (( lines_char , [ phi , nu , M , mu , p , points [idx , 5] , points [ idx , 6] , x , y , 1]) )


        else : # all other points
            deriv_plus = np.tan (phi + mu)

            if i == j:
                deriv_minus = np.tan(phi)
                xi , yi , xj , yj = points [ -( N_C - i +1) , 5] , points [ -( N_C - i +1) , 6] , points [ -( N_C - i ) , 5] , points [ -( N_C - i ) , 6]

            else:
                deriv_minus = np . tan ( phi - mu )
                xi , yi , xj , yj = points [ -1 , 5] , points [ -1 , 6] , points [ -(N_C - i ) , 5] , points [ -( N_C - i ) , 6]

            x , y = get_intersection_coordinates( deriv_minus , deriv_plus , xi , yi , xj , yj )

            if i == j : # Jet boundary
                ax1 . plot ([ points [ -( N_C - i +1) , 5] , x ] , [ points [ -( N_C - i+1) , 6] , y ] , c ='k', linestyle ='--')

            elif i != j:
                lines_char = np.vstack (( lines_char , [ phi , nu , M , mu , p ,points [ -1 , 5] , points [ -1 , 6] , x , y , 0]) )

            lines_char = np.vstack (( lines_char , [ phi , nu , M , mu , p , points[ -( N_C - i ) , 5] , points [ -( N_C - i ) , 6] , x , y , 1]) )

        # Add points to the final list
        points = np.vstack (( points , np . array ([[ phi , nu , M , mu , p , x , y ]]) ) )

        # Store the last point of the jet boundary . The value keeps overwriting until the required ( last ) point is reached .
        index_jb = len ( points ) -1



# SECTION  HIK:  wave interaction 3
# i are the inbound Gamma- characteristics , j are the outbound Gamma+
for j in range ( N_C ):
    for i in range (j , N_C ):

        # Calculate the properties
        idx = -1 -sum( range ( N_C - i ) ) -i

        if j == 0: # fan list cannot be used anymore , so use another method
            V_minus = points [ idx , 1] + points [ idx , 0]
        else:
            V_minus = points [ -( N_C - j ) , 1]+ points [ -( N_C - j ) , 0]

        if i == j : # Points on the symmetry axis. Start of a new j.
            phi = 0
            nu = V_minus # nu = V_minus (i)
            V_plus = nu - phi # constant over the entire gamma +characteristic , so only calculate when j changes

        else: # Is guaranteed to happen after the previous if - statement has already happened , so V_plus is defined .
            phi = ( V_minus - V_plus ) /2
            nu = ( V_minus + V_plus ) /2
        M = get_M_numerically( gamma , nu , M_0=mach_e )
        mu = np . arcsin (1/ M)
        p = get_p_from_M ( gamma , M,p_total )



        # Calculate the location
        if j == 0: # first row of points uses the pre - defined characteristics
            deriv_minus = np . tan ( points [ idx , 0] - points [ idx , 3]) # Take the gamma - characteristic

            if i == 0: # at symmetry line , no gamma + available . This if - condition corresponds to one point only .
                y = height /2
                x = points [ idx , 5] + (y - points [ idx , 6]) / deriv_minus

            else:
                deriv_plus = np . tan ( phi + mu )
                xi , yi , xj , yj = points [ idx , 5] , points [ idx , 6] , points [ -1 ,5] , points [ -1 , 6]
                x , y = get_intersection_coordinates ( deriv_minus , deriv_plus , xi , yi , xj , yj )
                lines_char = np . vstack (( lines_char , [ phi , nu , M , mu , p ,points [ -1 , 5] , points [ -1 , 6] , x , y , 1]) )

            # Add points on the characteristics
            points_char = data_on_char ( resolution , points , phi , nu , M , mu , p , x , y ,points [ idx , 5] , points [ idx , 6] , points_char )
            lines_char = np.vstack (( lines_char , [ phi , nu , M , mu , p , points [idx , 5] , points [ idx , 6] , x , y , 0]) )



        else : # the rest of the points uses not the pre - defined characteristics , but the previously calculated points
            deriv_minus = np . tan ( phi - mu ) # calculate the characteristic

            if i == j : # at the symmetry line , no gamma + available
                y = height / 2
                x = points [ -( N_C - j ) , 5]+( y - points [ -( N_C - j ) , 6]) / deriv_minus

            else:
                deriv_plus = np . tan ( phi + mu )
                xi , yi , xj , yj = points [ -( N_C - j ) , 5] , points [ -( N_C - j ) ,6] , points [ -1 , 5] , points [ -1 , 6]
                x , y = get_intersection_coordinates ( deriv_minus , deriv_plus , xi , yi , xj , yj )
                lines_char = np.vstack (( lines_char , [ phi , nu , M , mu , p ,points [ -1 , 5] , points [ -1 , 6] , x , y , 1]) )

            lines_char = np.vstack (( lines_char , [ phi , nu , M , mu , p , points[ -( N_C - j ) , 5] , points [ -( N_C - j ) , 6] , x , y , 0]) )

        # Add points to the final list
        points = np . vstack (( points , np . array ([[ phi , nu , M , mu , p , x , y ]]) ) )




# SECTION  after HIK:  wave interaction 4
# i are the inbound Gamma+ characteristics , j are the outbound Gamma-

i = 0 # Only the first row of points (i =0) , since the rest is beyond the shock and unnecessary.

for j in range (i , N_C ) :
    # Calculate the properties
    idx = -1 -sum( range ( N_C - j ) ) -j
    V_plus = points [ idx , 1] - points [ idx , 0]

    if i == j : # These are the points on the jet boundary . This point is the start of a new j.
        nu = nu_2 # nu_2 is the value on the jet boundary , and is constant .
        phi = nu - V_plus
        V_minus = nu + phi

    else:
        phi = ( V_minus - V_plus ) /2
        nu = ( V_minus + V_plus ) /2
    M = get_M_numerically ( gamma , nu , mach_e )
    mu = np . arcsin (1/ M)
    p = get_p_from_M ( gamma ,M, p_total )


    # Calculate the location
    idx = -1 -sum( range ( N_C - j ) ) -j # Index of the point from the previous non - simple region
    deriv_plus = np . tan ( points [ idx , 0]+ points [ idx , 3]) # phi and mu are the same on both points

    if j == 0: # At jet boundary , no gamma - available . This if - condition corresponds to one point only .
        deriv_minus = np . tan ( points [ index_jb , 0]) # index_jb is used here to indicate the required point at the jet boundary
        xi , yi , xj , yj = points [ index_jb , 5] , points [ index_jb , 6] , points [idx , 5] , points [ idx , 6]

    else:
        deriv_minus = np . tan ( phi - mu )
        xi , yi , xj , yj = points [ -1 , 5] , points [ -1 , 6] , points [ idx , 5] ,points [ idx , 6]

    x , y = get_intersection_coordinates ( deriv_minus , deriv_plus , xi , yi , xj , yj )

    if j == 0: # jet boundary has a different colour
        ax1 . plot ([ points [ index_jb , 5] , x ] , [ points [ index_jb , 6] , y ] , c ='k',linestyle ='--') # plotting jet boundary
        # Add points on the characteristics
        points_char = data_on_char ( resolution , points , phi , nu , M , mu , p , x , y ,points [ index_jb , 5] , points [ index_jb , 6] , points_char )

    else:
        lines_char = np . vstack (( lines_char , [ phi , nu , M , mu , p , points [ -1 ,5] , points [ -1 , 6] , x , y , 0]) )

    # Add points on the characteristics
    points_char = data_on_char ( resolution , points , phi , nu , M , mu , p , x , y , points [idx , 5] , points [ idx , 6] , points_char )
    lines_char = np . vstack (( lines_char , [ phi , nu , M , mu , p , points [ idx , 5] , points [ idx , 6] , x , y , 1]) )

    # Add points to the final list
    points = np . vstack (( points , np . array ([[ phi , nu , M , mu , p , x , y ]]) ) )

 # --- PLOTTING ROUTINE ---


# 1. Plot characteristic lines
for i in range(len(lines_char)):
    x0, y0, x1, y1 = lines_char[i, 5:9]
    gamma_type = lines_char[i, 9]
    if np.isnan(x0) or np.isnan(x1):
        continue
    # Gamma- in blue, Gamma+ in red
    if gamma_type == 0:
        ax1.plot([x0, x1], [y0, y1], c='blue', lw=0.6, alpha=0.6)
    else:
        ax1.plot([x0, x1], [y0, y1], c='red', lw=0.6, alpha=0.6)

# Add nozzle exit and symmetry line
ax1.axhline(y=height/2, color='k', lw=0.8, linestyle='--', label='Centerline')
ax1.axvline(x=0, color='gray', lw=1.0)

# Style plot
ax1.set_aspect('equal')
ax1.set_xlabel('x (m)')
ax1.set_ylabel('y (m)')
ax1.set_title('Characteristic Net for Underexpanded Jet')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()


from scipy.interpolate import griddata

# 1. Filter valid points
mask = ~np.isnan(points[:,5])
x_vals = points[mask,5]
y_vals = points[mask,6]
M_vals = points[mask,2]
p_vals = points[mask,4]

# 2. Mirror about centerline
y_center = height / 2
x_mirror = x_vals.copy()
y_mirror = 2*y_center - y_vals
M_mirror = M_vals.copy()
p_mirror = p_vals.copy()

# 3. Combine top & mirrored bottom
x_full = np.concatenate([x_vals, x_mirror])
y_full = np.concatenate([y_vals, y_mirror])
M_full = np.concatenate([M_vals, M_mirror])
p_full = np.concatenate([p_vals, p_mirror])

# 4. Define grid (cover entire y-range)
x_min = np.min(x_full)
x_max = np.max(x_full)
y_min = np.min(y_full)
y_max = np.max(y_full)
nx, ny = 600, 400
x_grid = np.linspace(x_min, x_max, nx)
y_grid = np.linspace(y_min, y_max, ny)
X, Y = np.meshgrid(x_grid, y_grid)

# 5. Interpolate
M_grid = griddata((x_full, y_full), M_full, (X,Y), method='linear')
p_grid = griddata((x_full, y_full), p_full, (X,Y), method='linear')

# 6. Mask invalid cells
M_grid = np.ma.masked_invalid(M_grid)
p_grid = np.ma.masked_invalid(p_grid)

# 7. Clip to physical range
M_grid = np.clip(M_grid, 1, 4)
p_grid = np.clip(p_grid, 0, 2.2*p_a)
from matplotlib.patches import Polygon
import matplotlib.cm as cm
import matplotlib.colors as mcolors


def plot_simple_regions(ax, points, lines_char, property_index=2, cmap_name='turbo', alpha=0.7):
    """
    Plot exact simple regions as patches.
    property_index: 2 for Mach, 4 for pressure
    """
    # Normalize for color map
    values = points[:, property_index]
    norm = mcolors.Normalize(vmin=np.min(values), vmax=np.max(values))
    cmap = cm.get_cmap(cmap_name)

    # Find all Gamma- / Gamma+ intersections
    # lines_char columns: phi, nu, M, mu, p, x0, y0, x1, y1, gamma_type
    for i, line in enumerate(lines_char):
        x0, y0, x1, y1, gamma_type = line[5], line[6], line[7], line[8], line[9]
        if np.isnan(x0) or np.isnan(x1):
            continue

        # Look for the adjacent characteristic to form a simple region
        for j in range(i + 1, len(lines_char)):
            line2 = lines_char[j]
            x2_0, y2_0, x2_1, y2_1 = line2[5], line2[6], line2[7], line2[8]
            if np.isnan(x2_0) or np.isnan(x2_1):
                continue

            # Condition: lines forming a rectangle (Gamma+ meets Gamma-)
            # They must share one endpoint (approx)
            tol = 1e-6
            shared_points = []
            for (xi, yi) in [(x0, y0), (x1, y1)]:
                for (xj, yj) in [(x2_0, y2_0), (x2_1, y2_1)]:
                    if np.hypot(xi - xj, yi - yj) < tol:
                        shared_points.append((xi, yi))

            if len(shared_points) == 1:
                # Form polygon from the 4 points
                verts = [(x0, y0), (x1, y1), (x2_1, y2_1), (x2_0, y2_0)]
                # Use value from first line for constant property
                val = line[property_index]
                color = cmap(norm(val))
                poly = Polygon(verts, facecolor=color, edgecolor='k', alpha=alpha)
                ax.add_patch(poly)
                break  # only match once per line


# --- Plot Mach with exact simple regions ---
figM, axM = plt.subplots(figsize=(10, 4))
# Base contour
cM = axM.contourf(X, Y, M_grid, levels=50, cmap='turbo')
plt.colorbar(cM, ax=axM, label='Mach number')
# Plot simple regions exactly
plot_simple_regions(axM, points, lines_char, property_index=2, cmap_name='turbo', alpha=0.1)
# Centerline
axM.plot([x_min, x_max], [height / 2, height / 2], 'k--', lw=1)
axM.set_aspect('equal')
axM.set_xlabel('x (m)')
axM.set_ylabel('y (m)')
axM.set_title('Mach Number Distribution with Simple Regions')
plt.tight_layout()
plt.show()

# --- Plot Pressure with exact simple regions ---
figP, axP = plt.subplots(figsize=(10, 4))
cP = axP.contourf(X, Y, p_grid, levels=50, cmap='viridis')
plt.colorbar(cP, ax=axP, label='Static Pressure [Pa]')
plot_simple_regions(axP, points, lines_char, property_index=4, cmap_name='viridis', alpha=0.6)
axP.plot([x_min, x_max], [height / 2, height / 2], 'k--', lw=1)
axP.set_aspect('equal')
axP.set_xlabel('x (m)')
axP.set_ylabel('y (m)')
axP.set_title('Pressure Distribution with Simple Regions')
plt.tight_layout()
plt.show()


from matplotlib.patches import Polygon
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# --- 1. Add inlet region points ---
x_inlet = np.array([0, 0])
y_inlet = np.array([0, height])
M_inlet = np.array([mach_e, mach_e])
p_inlet = np.array([p_e, p_e])

# --- 2. Add expansion fan ABC points ---
# Linear spacing along fan slope
N_fan_points = len(fan)
x_fan = np.linspace(0, 0.2, N_fan_points)  # adjust 0.2 to actual length of fan along x
y_fan = height/2 + np.linspace(0, 0.1, N_fan_points)  # approximate y spread
M_fan = fan[:,2]
p_fan = fan[:,4]

# --- 3. Add uniform region points (EFH, GIJ, etc.) ---
# Example: rectangle coordinates for EFH
x_uniform = np.array([0.2, 0.4, 0.4, 0.2])  # adjust x positions
y_uniform = np.array([0.45, 0.45, 0.55, 0.55])  # adjust y positions
M_uniform = np.full_like(x_uniform, fan[-1,2])  # Mach from bounding char
p_uniform = np.full_like(x_uniform, fan[-1,4])  # Pressure from bounding char

# --- 4. Combine all points with characteristic points ---
x_full = np.concatenate([x_vals, x_mirror, x_inlet, x_fan, x_uniform])
y_full = np.concatenate([y_vals, y_mirror, y_inlet, y_fan, y_uniform])
M_full = np.concatenate([M_vals, M_mirror, M_inlet, M_fan, M_uniform])
p_full = np.concatenate([p_vals, p_mirror, p_inlet, p_fan, p_uniform])

# --- 5. Interpolate on grid ---
M_grid = griddata((x_full, y_full), M_full, (X,Y), method='linear')
p_grid = griddata((x_full, y_full), p_full, (X,Y), method='linear')
M_grid = np.ma.masked_invalid(M_grid)
p_grid = np.ma.masked_invalid(p_grid)

# --- 6. Plot Mach with simple & uniform regions ---
figM, axM = plt.subplots(figsize=(10,4))
cM = axM.contourf(X, Y, M_grid, levels=50, cmap='turbo')
plt.colorbar(cM, ax=axM, label='Mach number')
axM.plot([x_min, x_max], [height/2, height/2], 'k--', lw=1)
axM.set_aspect('equal')
axM.set_xlabel('x (m)')
axM.set_ylabel('y (m)')
axM.set_title('Mach Number Distribution (Including Simple & Uniform Regions)')
plt.tight_layout()
plt.show()

# --- 7. Plot Pressure with simple & uniform regions ---
figP, axP = plt.subplots(figsize=(10,4))
cP = axP.contourf(X, Y, p_grid, levels=50, cmap='viridis')
plt.colorbar(cP, ax=axP, label='Static Pressure [Pa]')
axP.plot([x_min, x_max], [height/2, height/2], 'k--', lw=1)
axP.set_aspect('equal')
axP.set_xlabel('x (m)')
axP.set_ylabel('y (m)')
axP.set_title('Static Pressure Distribution (Including Simple & Uniform Regions)')
plt.tight_layout()
plt.show()




quit()
# 8. Plot Mach
figM, axM = plt.subplots(figsize=(10,4))
cM = axM.contourf(X, Y, M_grid, levels=50, cmap='turbo')
plt.colorbar(cM, ax=axM, label='Mach number')
axM.plot([x_min, x_max], [y_center, y_center], 'k--', lw=1)
axM.set_xlabel('x (m)')
axM.set_ylabel('y (m)')
axM.set_title('Mach Number Distribution (Full Plume)')
axM.set_aspect('equal')
plt.tight_layout()
plt.show()

# 9. Plot pressure
figP, axP = plt.subplots(figsize=(10,4))
cP = axP.contourf(X, Y, p_grid, levels=50, cmap='viridis')
plt.colorbar(cP, ax=axP, label='Static Pressure [Pa]')
axP.plot([x_min, x_max], [y_center, y_center], 'k--', lw=1)
axP.set_xlabel('x (m)')
axP.set_ylabel('y (m)')
axP.set_title('Static Pressure Distribution (Full Plume)')
axP.set_aspect('equal')
plt.tight_layout()
plt.show()
