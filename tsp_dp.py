"""
Formuleringen (bakåtrekursion):
    f(i, S)    = kortaste sträckan som återstår när man står i stad i och har besökt mängden S
    f(i, S)    = min över j utanför S av { D[i][j] + f(j, S + {j}) }
    f(i, alla) = D[i][start]                      (randvillkor: åk hem)

Kodning av mängden S:
    Stad 0 är startstaden och ingår aldrig i S. De övriga m = n - 1 städerna har var sin bit:
    bit j hör till stad j + 1. S lagras som ett heltal, där bit j är 1 om stad j + 1 är besökt.
        (S >> j) & 1      är stad j + 1 besökt?
        S | (1 << j)      S med stad j + 1 tillagd
        (1 << m) - 1      alla städer besökta (FULL)
"""
import itertools
import argparse
import csv
import json
import math
import time

import numpy as np

from numba import njit

EARTH_RADIUS_KM = 6371.0
START_CITY = "Stockholm"
CITIES_FILE = "huvudstader_eu.csv"
RESULTS_FILE = "results.json"


# ---------------------------------------------------------------------------
# Indata och avstånd
# ---------------------------------------------------------------------------

def read_cities(path):
    """Läser csv-filen med huvudstäderna.

    Filen har kolumnerna namn, land, latitud, longitud.
    Returnerar (names, lat, lon): tre lika långa följder i filens ordning.
    """
    with open(path, "r") as f:
        data = csv.DictReader(f)
        NAME_KEY = "namn"
        LAT_KEY = "latitud"
        LON_KEY = "longitud"
        names= []
        lat = []
        lon = []
        for row in data:
            names.append(row.get(NAME_KEY))
            lat.append(float(row.get(LAT_KEY)))
            lon.append(float(row.get(LON_KEY)))
        
        return (names, lat, lon)



def great_circle_km(lat1, lon1, lat2, lon2):
    """Storcirkelavståndet i km mellan två punkter givna i grader (haversine-formeln).

        a = sin²(Δφ/2) + cos(φ1) · cos(φ2) · sin²(Δλ/2)
        d = 2 · R · arcsin(√a)

    där φ är latitud och λ longitud i radianer, och R = jordens radie i km.
    """

    rlat1, \
    rlon1, \
    rlat2, \
    rlon2= tuple(map(math.radians, (lat1, lon1, lat2, lon2)))

    a = math.sin((rlat1 - rlat2)/2)**2 + math.cos(rlat1) * math.cos(rlat2) * math.sin((rlon1 - rlon2)/2)**2

    d = 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))

    return d



def distance_matrix(lat, lon):
    """Avståndsmatrisen D som en n x n numpy-matris med 8-bytestal.

    D[i][j] = avståndet i km mellan stad i och stad j. Symmetrisk, med noll på diagonalen.
    """
    n = len(lat)

    matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            matrix[i, j] = great_circle_km(lat[i], lon[i], lat[j], lon[j])
    
    return matrix



def order_by_distance(D, start):
    """Ordningen som städerna ska numreras i: start först, sedan närmast start först.

    Returnerar en lista med stadsnummer (index i D). Exempel: [23, 25, 10, ...].
    Ordningen gör att "de n första städerna" blir ett sammanhållet delproblem kring starten.
    """

    size = len(D)
    city_nodes = sorted([j for j in range(size)], key=lambda j: D[start][j])

    return city_nodes



def tour_length(D, tour):
    """Längden av en rundtur, med vägen tillbaka till första staden.

    tour är en lista med stadsnummer, till exempel [0, 3, 2, 1]. Stad 0 upprepas inte sist.
    """

    total_length = 0

    for i in range(len(tour)-1):
        total_length += D[tour[i]][tour[i+1]]
    
    total_length += D[tour[-1]][tour[0]]

    return total_length


# ---------------------------------------------------------------------------
# Dynamisk programmering
# ---------------------------------------------------------------------------
@njit
def full_set(m):
    """Mängden där alla m städer är besökta: m ettor, alltså talet 2^m -1"""
    return (1 << m) - 1

@njit
def is_visited(S, j):
    """True om stad j+1 ingår i S, alltså om bit j är satt"""
    return (S >> j) & 1 == 1

@njit
def add_city(S, j):
    """Mängden S med stad j+1 tillagd. Ger ett nytt tal, S självt ändras inte."""
    return S | (1 << j)


@njit
def make_table(m):
    """En tom tabell f: 2^m rader och m kolumner, fylld med oändlighet, i 4-bytestal."""

    return np.full((1 << m, m), np.inf, dtype=np.float32)

@njit
def way_home(D, i):
    """Avståndet från stad i+1 hem till start (stad 0). Används i randvillkoret."""
    return D[i+1, 0]

@njit
def step_distance(D, i, j):
    """Avståndet från stad i+1 till stad j+1, alltså mellan kolumn i och kolumn j."""
    return D[i+1, j+1]

@njit
def remaining_after(f, S, j):
    """Det som återstår när man åkt vidare till stad j+1: rutan f[S + {j}][j]"""
    return f[add_city(S,j), j]

def cities_in(S,m):
    """Stadsnumren i S som en lista. Bara för utskrift och felsökning, inte i held_karp"""
    return [j + 1 for j in range(m) if (S >> j) & 1 == 1]

@njit
def best_continuation(D, f, S, i, m):
    """Värdet i rutan f[S][i] när inte alla städer är besökta: minimeringen i rekursionen.

    Man står i stad i + 1 och har besökt S. För varje obesökt stad j + 1 är kostnaden
        step_distance(D, i, j) + remaining_after(f, S, j)
    och funktionen returnerar den minsta av dem.

    Pseudokod:
        best = oändligheten
        för j från 0 till m - 1:
            om is_visited(S, j): hoppa över                # redan besökt
            value = step_distance(D, i, j) + remaining_after(f, S, j)
            om value < best: best = value
        returnera best

    """

    best = np.inf
    for j in range(m):
        if is_visited(S, j):
            continue            # stad j+1 redan besökt

        value = step_distance(D, i, j) + remaining_after(f, S, j)

        if value < best:
            best = value
    
    return best



@njit
def held_karp(D):
    """Fyller tabellen f med bakåtrekursion. Det här är kärnan i metoden.

    D är en n x n numpy-matris där stad 0 är start.
    Returnerar f med 2^m rader och m kolumner (m = n - 1) och 4-bytestal (np.float32):
        f[S][i] = kortaste sträckan som återstår när man står i stad i + 1 och har besökt S.
    Platser där stad i + 1 inte ingår i S används inte och får behålla värdet oändligheten.

    Pseudokod:
        m = n - 1
        FULL = full_set(m)
        f = make_table(m)
        för S från FULL ned till 1:                    # större mängder först
            för i från 0 till m - 1:
                om inte is_visited(S, i): hoppa över   # rutan finns inte
                om S == FULL:
                    f[S][i] = way_home(D, i)           # randvillkor: åk hem
                annars:
                    f[S][i] = best_continuation(D, f, S, i, m)
        returnera f

    Att S går från FULL ned till 1 räcker: S med en bit tillagd är alltid ett större tal än S,
    så värdet som slås upp är redan beräknat.

    """
    n = D.shape[0]
    m = n - 1
    full = full_set(m)
    f = make_table(m)
    for S in range(full, 0, -1):
        for i in range(m):
            if not is_visited(S, i):
                continue
            elif S == full:
                f[S][i] = way_home(D, i)
            else:
                f[S][i] = best_continuation(D, f, S, i, m)
    return f




def best_first_city(D, f):
    """Den sista minimeringen: vilken stad ska man åka till först från start?

    Returnerar (length, j), där
        length = min över j av D[0][j + 1] + f[1 << j][j]    hela rundturens längd
        j      = det j som gav minimum (första staden är alltså stad j + 1)
    """

    m = D.shape[0] - 1
    best = np.inf
    best_j = -1

    for j in range(m):
        value =  D[0][j + 1] + f[1 << j][j]
        if value < best:
            best = value
            best_j = j

    return (float(best), best_j)



def reconstruct_tour(D, f):
    """Uppnystning: läser ut den optimala rundturen ur tabellen, framifrån.

    Returnerar en lista med n stadsnummer som börjar med 0. Stad 0 upprepas inte sist.

    Pseudokod:
        tour = [0];  S = 0;  here = 0                  # here = staden vi står i
        upprepa m gånger:
            välj det j utanför S som minimerar D[here][j + 1] + f[S med bit j satt][j]
            lägg j + 1 sist i tour;  sätt bit j i S;  here = j + 1
        returnera tour
    """
    m = D.shape[0] - 1
    tour = [0]
    S = 0
    here = 0

    for _ in range(m):
        best = np.inf
        best_j = -1
        for j in range(m):
            if is_visited(S, j):
                continue        # stad j+1 redan besökt

            value = D[here, j+1] + f[add_city(S,j), j] # åk dit, sedan det som återstår

            if value < best:
                best = value
                best_j = j

        tour.append(best_j + 1)
        S = add_city(S, best_j)

        here = best_j + 1

    return tour



# ---------------------------------------------------------------------------
# Jämförelser utan dynamisk programmering
# ---------------------------------------------------------------------------

def brute_force(D):
    """Testar alla ordningar och returnerar (length, tour) för den kortaste rundturen.

    Bara för verifiering: med n städer finns (n - 1)! ordningar, så använd den för högst 9-10 städer.
    """
    n = D.shape[0]
    best = np.inf
    best_tour = None
    for order in itertools.permutations(range(1, n)):
        tour = [0] + list(order)

        length = tour_length(D, tour)
        
        if length < best:
            best = length
            best_tour = tour

    return best, best_tour


def nearest_neighbour(D):
    """Närmaste granne-regeln: res hela tiden till den närmaste stad som inte är besökt.

    Returnerar rutten som en lista med n stadsnummer som börjar med 0.
    Ger en rundtur direkt, men ingen garanti för att den är kortast.
    """
    n = D.shape[0]
    tour = [0]

    visited = [True] + [False] * (n - 1)

    for _ in range(n-1):
        here = tour[-1]

        nearest = -1

        for j in range(n):
            if visited[j]:
                continue
            if nearest == -1 or D[here, j] < D[here, nearest]:
                nearest = j
            
        tour.append(nearest)
        visited[nearest] = True
    
    return tour


# ---------------------------------------------------------------------------
# Körning och mätning
# ---------------------------------------------------------------------------

def run_series(n_min, n_max):
    """Löser problemet för n_min, ..., n_max städer, mäter tiden och skriver results.json.

    Läser CITIES_FILE och skriver RESULTS_FILE i arbetskatalogen. Filen ska innehålla en lista
    med en post per antal städer:

        {"n": 12,
         "tour": ["Stockholm", "Helsingfors", ...],    stadsnamn i besöksordning, Stockholm först
         "length_km": 4254.5,                          rundturens längd
         "time_s": 0.004,                              tiden för held_karp, i sekunder
         "states": 11264,                              m * 2^(m - 1), antalet riktiga tillstånd
         "memory_mb": 0.09}                            tabellens storlek, f.nbytes / 1e6

    Två frivilliga fält används i bildspelet: "nn_length_km" (närmaste granne) och
    "brute_time_s" (tiden för brute_force, bara för små n).

    Pseudokod:
        läs städerna, räkna D och ordna om med order_by_distance (Stockholm först)
        kör held_karp en gång på ett litet fall         # så att Numba hinner kompilera
        för n från n_min till n_max:
            D_n = avståndsmatrisen för de n första städerna
            starta klocka;  f = held_karp(D_n);  stoppa klocka
            tour = reconstruct_tour(D_n, f)
            kontrollera att tour_length(D_n, tour) är lika med längden från best_first_city
            spara en post
        skriv alla poster till RESULTS_FILE

    Tips:
        np.ascontiguousarray(D[:n, :n]) ger en egen, sammanhängande matris, vilket Numba vill ha.
        time.perf_counter() ger en klocka som passar för tidmätning.
        json.dump(..., ensure_ascii=False) behåller å, ä och ö i filen.
    """
    names, lat, lon = read_cities(CITIES_FILE)
    D_file = distance_matrix(lat, lon)
    order = order_by_distance(D_file, list(names).index(START_CITY))
    names = [names[i] for i in order]
    
    D_all = D_file[np.ix_(order, order)]

    # uppvärmning
    held_karp(np.ascontiguousarray(D_all[:4, :4]))


    results = []
    for n in range(n_min, n_max + 1):
        D = np.ascontiguousarray(D_all[:n, :n])  # Dom första n städerna
        start_time = time.perf_counter()
        f = held_karp(D)
        seconds_passed = time.perf_counter() - start_time

        length, _ = best_first_city(D, f)
        tour = reconstruct_tour(D, f)

        tour_km = float(tour_length(D, tour))

        if abs(tour_km - length) > 0.5:
            raise RuntimeError(f"n = {n}: uppnystning ger {tour_km:.1f} km men tabellen {length:.1f} km")

        m = n - 1

        record = {
            "n": n,
            "tour": [names[i] for i in tour],
            "length_km": round(tour_km, 1),
            "time_s": seconds_passed,
            "states": m * 2 ** (m-1),
            "memory_mb": f.nbytes / 1e6,
            "nn_length_km": round(float(tour_length(D, nearest_neighbour(D))))
        }

        results.append(record)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=1)

    return results




def main():
    parser = argparse.ArgumentParser(description="Kortaste rundturen genom EU:s huvudstäder")
    parser.add_argument("--n-min", type=int, default=4, help="minsta antal städer (standard 4)")
    parser.add_argument("--n-max", type=int, default=12,
                        help="största antal städer (standard 12, hela problemet är 27)")
    args = parser.parse_args()
    run_series(args.n_min, args.n_max)
    print(f"Skrev {RESULTS_FILE} för {args.n_min}-{args.n_max} städer.")


if __name__ == "__main__":
    main()
