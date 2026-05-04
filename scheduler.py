import pulp
import pandas as pd

# --- 1. DATA STRUCTURES (From Instance 6) ---
nurses = list("ABCDEFGHIJKLMNOPQR")
shifts = ['E', 'D', 'L']
days = list(range(28))
shift_duration = 480

# Hard Constraints: Eligibility (B can only do L, etc.)
eligibility = {
    'A': ['E', 'D'], 'B': ['L'], 'C': ['D', 'L'], 'D': ['E', 'D'],
    'E': ['E', 'D', 'L'], 'F': ['E', 'L'], 'G': ['E', 'L'], 'H': ['L'],
    'I': ['D'], 'J': ['E', 'L'], 'K': ['D', 'L'], 'L': ['E', 'D', 'L'],
    'M': ['E', 'D', 'L'], 'N': ['E', 'D', 'L'], 'O': ['E', 'D', 'L'],
    'P': ['E', 'D', 'L'], 'Q': ['E', 'D'], 'R': ['E', 'D', 'L']
}

# Hard Constraints: Workload (Min/Max Minutes)
workload = {
    'A': (7680, 8640), 'B': (7680, 8640), 'C': (7680, 8640), 'D': (7680, 8640),
    'E': (7680, 8640), 'F': (7680, 8640), 'G': (7680, 8640), 'H': (7680, 8640),
    'I': (7680, 8640), 'J': (7680, 8640), 'K': (7680, 8640), 'L': (7680, 8640),
    'M': (7680, 8640), 'N': (7680, 8640), 'O': (7680, 8640), 
    'P': (3360, 4320), 'Q': (3360, 4320), 'R': (3360, 4320)
}

# Hard Constraints: Forbidden Successions (D->E, L->E, L->D)
forbidden_next = {'D': ['E'], 'L': ['E', 'D']}

# Hard Constraints: Mandatory Days Off
days_off = {
    'A': [18, 19], 'B': [24, 25], 'C': [22, 23], 'D': [4, 5], 'E': [23, 27],
    'F': [11, 12], 'G': [16, 20], 'H': [9, 13], 'I': [17, 27], 'J': [14, 15],
    'K': [15, 16], 'L': [11, 12], 'M': [2, 23], 'N': [16, 17], 'O': [0, 1],
    'P': [4, 24], 'Q': [11, 16], 'R': [26, 27]
}

# Soft Constraints: Shift ON Requests (Employee, Day, Shift, Weight)
on_reqs = [
    ('A', 0, 'E', 3), ('B', 0, 'L', 2), ('I', 3, 'D', 3), ('J', 11, 'L', 3)
    # Add more from your text block as needed
]

# Soft Constraints: Shift OFF Requests (Employee, Day, Shift, Weight)
off_reqs = [
    ('A', 11, 'D', 3), ('J', 2, 'E', 3), ('N', 0, 'D', 2)
    # Add more from your text block as needed
]

# --- 2. INITIALIZE PROBLEM ---
prob = pulp.LpProblem("Nurse_Optimizer_Full", pulp.LpMinimize)

# Decision Variables: x[nurse][day][shift]
x = pulp.LpVariable.dicts("work", (nurses, days, shifts), cat=pulp.LpBinary)

# --- 3. HARD CONSTRAINTS ---

for n in nurses:
    # 1. Max one shift per day
    for d in days:
        prob += pulp.lpSum([x[n][d][s] for s in shifts]) <= 1
        
    # 2. Total Minutes (Workload)
    min_m, max_m = workload[n]
    total_m = pulp.lpSum([x[n][d][s] for d in days for s in shifts]) * shift_duration
    prob += total_m >= min_m
    prob += total_m <= max_m

    # 3. Eligibility (No E/D for Nurse B, etc.)
    for d in days:
        for s in shifts:
            if s not in eligibility[n]:
                prob += x[n][d][s] == 0

    # 4. Mandatory Days Off
    for d in days_off.get(n, []):
        for s in shifts:
            prob += x[n][d][s] == 0

    # 5. Shift Successions (Rest Periods)
    for d in range(27):
        for s1, forbidden_list in forbidden_next.items():
            for s2 in forbidden_list:
                prob += x[n][d][s1] + x[n][d+1][s2] <= 1

# --- 4. OBJECTIVE FUNCTION (SOFT CONSTRAINTS) ---

# Penalty for missing 'Shift ON' requests
penalty_on = pulp.lpSum([weight * (1 - x[emp][day][sh]) for emp, day, sh, weight in on_reqs])

# Penalty for ignoring 'Shift OFF' requests
penalty_off = pulp.lpSum([weight * x[emp][day][sh] for emp, day, sh, weight in off_reqs])

prob += penalty_on + penalty_off

# --- 5. SOLVE ---
print("Solving the 28-day schedule...")
# Use msg=1 if you want to see the solver logs
prob.solve(pulp.PULP_CBC_CMD(msg=0))

# --- 6. OUTPUT & VALIDATION ---
if pulp.LpStatus[prob.status] == 'Optimal':
    print(f"Status: {pulp.LpStatus[prob.status]}")
    print(f"Total Penalty Score: {pulp.value(prob.objective)}")
    
    # Build Table
    res = []
    for d in days:
        row = {"Day": d}
        for n in nurses:
            assigned = "OFF"
            for s in shifts:
                if pulp.value(x[n][d][s]) == 1:
                    assigned = s
            row[n] = assigned
        res.append(row)
    
    df = pd.DataFrame(res)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    
    print("\n--- Final Roster ---")
    print(df.to_string(index=False))

    # Simple Validation Check for Nurse B
    b_shifts = df['B'].unique()
    print(f"\nValidation: Nurse B shifts found: {b_shifts} (Should only be L or OFF)")
else:
    print("Infeasible: The rules are too strict. No solution exists.")