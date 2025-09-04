import pandas as pd
from statsmodels.stats.proportion import proportions_ztest

df = pd.read_csv("ncr_ride_bookings.csv")
df["BookingSuccess"] = df["Booking Status"].apply(lambda x: 1 if str(x).lower().strip() == "completed" else 0)

# A = Uber XL, B = others
group_a = df[df["Vehicle Type"] == "Uber XL"]["BookingSuccess"]
group_b = df[df["Vehicle Type"] != "Uber XL"]["BookingSuccess"]

count = [group_a.sum(), group_b.sum()]
nobs = [len(group_a), len(group_b)]

z_stat, p_val = proportions_ztest(count, nobs, alternative='larger')

print("Z-statistic:", z_stat)
print("P-value:", p_val)

if p_val < 0.05:
    print("✅ Uber XL significantly improves booking success")
else:
    print("❌ No significant difference")
