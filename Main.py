
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from scipy.stats import norm #required for particle weighting using Normal Dist / Gaussian scoring


class Map:
    """The already known map the robot navigates through"""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height

        #Grid / 2D Array - the Map
        self.grid = np.zeros((height, width), dtype=np.uint8) #(rows (height), columns (width)) #dtype arg tells numpy to store values as ints instead of floats - more efficient since this grid will be 0 or 1's.


    def add_obstacle(self, x, y, w, h): #to mark section of grid as filled - set those cells = 1 -> in this way creating a map.
        # numpy means don't need to select / loop to each cell, can select by full rectangle.
        self.grid[y:y+h, x:x+w] = 1 #.grid[row_start:row_end, col_start:col_end] #rows correspond to y, columns to x


    def is_free(self, x:float, y:float):
        # take x,y coordinate, return true if inside map border & not an obstacle. #Two boolean checks
        xi, yi = int(x), int(y)

        if xi < 0 or xi >= self.width or yi < 0 or yi >= self.height: #if within map boundaries
            return False

        if self.grid[yi, xi] == 0: #if cell is filled or not
            return True

        return False #return false if cell specified is an obstacle


@dataclass #dataclass use - this class is just containing data
class Particle: #theta in rads #weight - particle weighting #all values with type hints
    x:float
    y:float
    theta:float
    weight:float = 1.0


    #robot moves in x,y,theta - particles are moved by the same change - but, with de minimis random error added.
    #aim of this error is to match real-world exectuion error - motors etc.
    #Want to avoid the particle cloud collapsing prematurely - doing this means hypotheses will stay spread out enough to track the robot if it drifts.
    #Noise added using normal (Gaussian) distribution.
    #np.random.normal(mean, std) can be used to get a random number from a normal distribution

    #mean = 0 because normal dist curve centered at 0.
    def move(self, dx, dy, dtheta, map_): #is a method on Particle class. #moving one particle at a time
        old_x = self.x
        old_y = self.y

        self.x += dx + np.random.normal(0, 0.5) #normal dist, centered 0, std x dev -> 0.5
        self.y += dy + np.random.normal(0, 0.5)
        self.theta += dtheta + np.random.normal(0, 0.02) #normal dist, centered 0, std x dev -> 0.02 (~1 deg)


        if not map_.is_free(self.x, self.y):
            self.x = old_x + np.random.normal(0, 0.5)
            self.y = old_y + np.random.normal(0, 0.5)
            if not map_.is_free(self.x, self.y):
                self.x = old_x
                self.y = old_y


def create_particles(n:int, map_:Map)-> list[Particle]: #map_ - to avoid Python in-built Map function #map_ type is Map - created earlier.
    #creating empty list of free positions (random x,y & theta positions) and filling them with particles
    particles = []
    n_rand_x_pos = np.random.uniform(0,map_.width,n)
    n_rand_y_pos = np.random.uniform(0,map_.height,n)
    n_rand_theta_vals = np.random.uniform(0,2*np.pi, n)
    #using np.random.uniform() instead of random sample - avoids import of random, and return needed is flaots, not ints.

    #loops over x,y, theta simultaneously, check each combo is free on map, if yes - append new particle to list.
    for a,b,c in zip(n_rand_x_pos, n_rand_y_pos, n_rand_theta_vals):
        if map_.is_free(a,b) is True:
            particles.append(Particle(x=a, y=b, theta=c)) #creates new instance once map free condition met

    return particles


#Sensor model - robot will use rangefinder sensors, aimed in 8 evenly spaced directions (360), looking for distance to nearest wall.
#for every particle, potentially the robots positon, will have 8 simulated rangefinder 'rays' in the same directions.
#distance to nearest wall in each direction measured.
#starting at particle and moving out in increments until wall hit / max range.
#Then, compares the particle's 8 predicted readings with the robot's actual 8 readings.
#high match - increase particle weight, low match - decrease particle weight.

def cast_ray(map_, x, y, angle, max_range=40.0):
    dist_count = 0
    while dist_count < float(max_range):
        dist_count += 0.5
        cx = (x + dist_count * np.cos(angle)) #cx & cy - avoids overwriting x & y
        cy = (y + dist_count * np.sin(angle))
        if map_.is_free(cx,cy) is False:
            return(dist_count)

    return max_range


#sensing func to sim full set of sensor readings from a postion - returns all 8 distances
#np.linspace(start, stop, Z) can be used to generate Z evenly spaced values between start and stop
def sense(map_, x, y, theta):
    angles = np.linspace(theta, theta + 2*np.pi, 8, endpoint=False) #np.linspace de(0, 360, 4) gives [0, 120, 240, 360].Yte 0 deg and 360 deg are the
    # same direction on a circle - using endpoint=False as a method to not count the last value as one of the 'Z' number of returns.
    sense_output = []
    for angle in angles:
        sense_output.append(cast_ray(map_, x, y, angle))
    return sense_output


#particle weighting -> sim of particle sense if robot and particle @ same pos.
#closer the ans is to robot actual reads = particle weight ++
def update_weights(particles, real_reading, map_):
    for particle in particles:
        predicted = sense(map_, particle.x, particle.y, particle.theta)
        weight = 1.0
        for re, pred in zip(real_reading, predicted):
            weight *= norm.pdf(re, loc=pred, scale=40.0) #scale=5 being standard dev - small scale = stricter filter - tune accordingly (1->20)
        particle.weight = weight


def draw_animated(map_, particles, robot_pos, ax):
    """Takes a Map & list of particles & displays them"""
    ax.clear()
    ax.imshow(map_.grid, cmap='gray_r', origin='lower',
              extent=[0, map_.width, 0, map_.height])

    px = [p.x for p in particles] #return p.x for each p in particles, using list comprehensions to make a list from another list without a full loop.
    py = [p.y for p in particles]
    weights = np.array([p.weight for p in particles])
    weights = weights / weights.max()

    ax.scatter(px, py, s=(weights * 25).astype(float),
               c=weights, cmap='hot', alpha=0.5) #addition of .astype(float) after s param because [weights after normalisation is NumPy array, but multiplying it by 50 isn't enough — matplotlib wants size values to be strictly floats.]
    ax.plot(robot_pos[0], robot_pos[1], marker='*',
            color='cyan', markersize=18, markeredgecolor='black')
    ax.set_xlim(0, map_.width)
    ax.set_ylim(0, map_.height)
    ax.set_aspect('equal')


# def draw(map_:Map, particles: list[Particle]):
#     """Takes a Map & list of particles & displays them"""
#     fig, ax = plt.subplots(figsize=(7,7)) #creates a figure and axes
#     ax.imshow(map_.grid, cmap='gray_r', origin='lower', extent=[0, map_.width, 0, map_.height]) #draws the map grid
#     px = [p.x for p in particles]#return p.x for each p in particles, using list comprehensions to make a list from another list without a full loop.
#     py = [p.y for p in particles]
#
#     weights = list(p.weight for p in particles)
#     weights = np.array(weights) / max(weights)
#
#     ax.scatter(px, py, s=(weights*25).astype(float), c=weights, cmap='hot', alpha=0.4) #addition of .astype(float) after s param because [weights after normalisation is NumPy array, but multiplying it by 50 isn't enough — matplotlib wants size values to be strictly floats.]
#     plt.show()


#Resampling to kill weak particles & clone strong particles until cloud of particles collapses to true location.
#Algorithm being used: Low-Variance Resampling - particles occupy segments proportional to weight - stepping through segments in equal
# intervals & collecting the particles at those points - will end up with a list of the segments multiplied by how often they occured - looking like: P1x0, P2×1, P3×3, P4×1, P5x0
#From here, weakest (least-occuring) particles - P1 & P5 will be deleted, with particles being cloned from the remaining 'stronger' particles.

#because the steps are equal and only one random number (starting point) being picked, results in a fair, low-noise representation of the distribution.
#Independent random sampling (using different intervals) could get unlucky and undersample a certain segment - e.g. P3 from the example above.

def resample(particles):
    #normalised weights - NumPy array with all values summing to 1
    weights = np.array([p.weight for p in particles])
    normalised_weights = weights / weights.sum() #dividing weights by sum total so they sum to 1

    N = len(particles) #total no. particles
    start_pos = np.random.uniform(0,  1/N) #random starting point between 0 & 1/N
    resampled = []
    cumulative = np.cumsum(normalised_weights) #cumulative sum NumPy func #step through the weights in equal intervals of (1/N), collecting the particles
    for i in range(N):
        current_pos = start_pos + i * (1/N)
        particle_exceeds = particles[np.searchsorted(cumulative, current_pos)] #returns the index of the first element in cumulative that is greater than position # finding first particle whose cumulative weight exceeds that position
        resampled.append(particle_exceeds)
    return resampled


if __name__ == '__main__':
    np.random.seed(42)

    world = Map(width=100, height=100)
    #world.add_obstacle(x,y,w,h)#adding outer borders to Map
    world.add_obstacle(0,0,100,2)
    world.add_obstacle(0,98,100,2)
    world.add_obstacle(0,2,2,100)
    world.add_obstacle(98,2,2,100)
    #map interior obstacles
    world.add_obstacle(20, 20, 15, 3)
    world.add_obstacle(60, 40, 3, 25)
    world.add_obstacle(30, 65, 25, 3)
    world.add_obstacle(90, 40, 3, 25)
    world.add_obstacle(30, 87, 25, 3)

    particles = create_particles(2000, world)  # may gen less than 1000 particles as any rand pos that would be inside the outer wall gets filtered out by is_free() above and never gets added to the list.


    # set robot initial pos - robot moves in a circle at the centre of map
    robot_x, robot_y, robot_theta = 70.0, 50.0, 0.0

    plt.ion()  # interactive mode — figures update without blocking
    fig, ax = plt.subplots(figsize=(7, 7))

    for i in range(50):
        #robot position on a circle with radius 20 around centre
        new_x = 50 + 20 * np.cos(i * 0.2)
        new_y = 50 + 20 * np.sin(i * 0.2)
        dx = new_x - robot_x
        dy = new_y - robot_y
        robot_x, robot_y = new_x, new_y

        #Moving every particle by the same delta with noise
        for p in particles:
            p.move(dx, dy, 0.0, world) #move particle by the same delta #p.move takes the deltas, not the robot's actual positon


        #first robot sensing from true position
        real_reading = sense(world, robot_x, robot_y, robot_theta)
        update_weights(particles, real_reading, world)

        particles = resample(particles) #calls resample and reassigns the result back to particles #resample line to only run every 3rd iteration
        for p in particles:
            p.weight = 1.0 #resets all particle weights back to 1.0 so they start fresh each iteration

        particle_list = [p.weight for p in particles]
        print(f'minimum weight: {min(particle_list):.2e} \nmaximum weight: {max(particle_list):.2e}') #':.2e' to format string correctly

        draw_animated(world, particles, (robot_x, robot_y), ax) # passing the map obj and the particle list
        plt.pause(0.1)  # 100ms pause between frames

    plt.ioff()
    plt.show()



