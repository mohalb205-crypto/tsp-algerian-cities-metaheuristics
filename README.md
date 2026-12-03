# Traveling Salesman Problem - 20 Algerian Cities

Solving the Traveling Salesman Problem (TSP) on 20 Algerian cities using six
metaheuristic algorithms. The tour starts from Algiers, visits each city
exactly once, and returns to Algiers. The goal is to minimize the total
distance travelled.

## Algorithms

- **Random search**: generates 200,000 random tours and keeps the best one.
- **Local search**: steepest-descent with the 2-opt neighborhood (examines all
  neighbors and takes the best), with 50 random restarts.
- **Hill climbing**: stochastic first-improvement (accepts a random neighbor
  only if it improves the tour), with 30 random restarts.
- **Simulated annealing**: sometimes accepts worse solutions with a
  probability that decreases as the temperature cools, which helps escape
  local optima.
- **Tabu search**: explores 2-opt neighbors while keeping a tabu list of
  recent moves to avoid cycling, with an aspiration criterion.
- **Genetic algorithm**: population of 300 tours, tournament selection,
  order crossover (OX), 2-opt mutation and elitism.

## Problem definition

- 20 Algerian cities (coordinates in `algeria_20_cities_xy.csv`, converted
  from latitude/longitude to x/y in km)
- Start and end city: Algiers
- Each city is visited exactly once
- Distance: Euclidean, computed on the x/y coordinates
- Objective: minimize the total tour distance

## Results

| Algorithm           | Distance (km) | Time (s) | Gap to best (%) |
|---------------------|---------------|----------|-----------------|
| Random search       | 3695.36       | 1.65     | 58.66           |
| Local search        | 2329.15       | 0.64     | 0.00            |
| Hill climbing       | 2329.15       | 3.94     | 0.00            |
| Simulated annealing | 2329.15       | 1.87     | 0.00            |
| Tabu search         | 2329.15       | 1.15     | 0.00            |
| Genetic algorithm   | 2347.61       | 3.73     | 0.79            |

Four algorithms found the same best tour (2329.15 km). Local search was the
fastest of them. Random search was clearly the worst, and the genetic
algorithm ended 0.79% above the best.

### Tours found
![Tours](tournees.png)

### Convergence
![Convergence](convergence.png)

## How to run

Install the dependencies:

    pip install numpy pandas matplotlib

Run the solver (the CSV file must be in the same folder):

    python solution.py

It prints each algorithm's tour and distance, then saves
`resultats_tsp.csv`, `tournees.png` and `convergence.png`.

## Project structure

- `solution.py`: implementation of the six algorithms, comparison and plots
- `algeria_20_cities_xy.csv`: city names, coordinates (lat/lon and x/y in km)
- `resultats_tsp.csv`: results table
- `tournees.png`: tours found by each algorithm
- `convergence.png`: convergence curves

## Author

Mohamed Laib - AI engineering student
