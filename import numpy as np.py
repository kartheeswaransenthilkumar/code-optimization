import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, LinearRegression
from scipy import stats

np.random.seed(2)

n = 50000

data = pd.DataFrame({
    'A': np.random.randint(10, 100, n),
    'B': np.random.randint(100, 1000, n),
    'C': np.random.randint(1, 50, n)
})

data['Target'] = (data['A'] + data['B']/100 > 20).astype(int)

print(data.head())

start = time.time()
corr_loop = []
for i in data.columns:
    for j in data.columns:
        corr_loop.append(data[i].corr(data[j]))
end = time.time()
time_corr_loop = end - start
print("Loop Correlation Time:", time_corr_loop)

start = time.time()
corr_fast = data.corr()
end = time.time()
time_corr_fast = end - start
print("Optimized Correlation Time:", time_corr_fast)

X = data[['A','B','C']]
y = data['Target']

model = LogisticRegression()
model.fit(X, y)

print("Prediction:", model.predict([[30, 500, 10]]))

X_lr = data[['A']]
y_lr = data['B']

lr = LinearRegression()
lr.fit(X_lr, y_lr)

pred_line = lr.predict(X_lr)

sample = data.sample(frac=0.25)
print("Sample Size:", len(sample))

sample_mean = data['B'].mean()
population_mean = 500
std_dev = data['B'].std()
size = len(data)

z = (sample_mean - population_mean) / (std_dev/np.sqrt(size))
p_value = 1 - stats.norm.cdf(z)

print("Z value:", z)
print("P value:", p_value)

arr = np.array(data['B'])

start = time.time()
total = 0
for i in arr:
    total += i
end = time.time()
time_sum_loop = end - start
print("Loop Sum Time:", time_sum_loop)

start = time.time()
total_fast = np.sum(arr)
end = time.time()
time_sum_fast = end - start
print("Optimized Sum Time:", time_sum_fast)

print("Mean:", np.mean(arr))
print("Product:", np.prod(arr[:100]))
print("Reshape:\n", arr[:400].reshape(20,20))
print("Transpose:\n", arr[:400].reshape(20,20).T)

dirty = data.copy()
dirty.iloc[0,0] = np.nan
dirty.iloc[1,1] = 'invalid'

dirty = dirty.apply(pd.to_numeric, errors='coerce')
dirty.fillna(dirty.mean(), inplace=True)

returns = np.random.choice([0.05, 0.1, 0.15, 0.2], size=500)

start = time.time()
price = 100
sim = []
for r in returns:
    price = price * (1 + r)
    sim.append(price)
end = time.time()
time_sim_loop = end - start
print("Loop Simulation Time:", time_sim_loop)

start = time.time()
optimized_sim = 100 * np.cumprod(1 + returns)
end = time.time()
time_sim_fast = end - start
print("Optimized Simulation Time:", time_sim_fast)

data['Score'] = data['A'] * data['C']

start = time.time()
labels = []
for i in data['Score']:
    if i > 1500:
        labels.append(1)
    else:
        labels.append(0)
end = time.time()
time_label_loop = end - start
print("Loop Label Time:", time_label_loop)

start = time.time()
data['Label'] = (data['Score'] > 1500).astype(int)
end = time.time()
time_label_fast = end - start
print("Optimized Label Time:", time_label_fast)

data['Result'] = data['A'] * data['B']

start = time.time()
mean_loop = sum(data['Result']) / len(data)
end = time.time()
time_mean_loop = end - start
print("Loop Mean Time:", time_mean_loop)

start = time.time()
mean_fast = np.mean(data['Result'])
end = time.time()
time_mean_fast = end - start
print("Optimized Mean Time:", time_mean_fast)

print("High Label Rate:", data['Label'].mean())
print("Final Correlation:\n", data.corr())

plt.figure()
plt.hist(data['A'])
plt.title("Distribution of Feature A")
plt.xlabel("A")
plt.ylabel("Frequency")
plt.show()

plt.figure()
plt.scatter(data['A'], data['B'])
plt.title("A vs B")
plt.xlabel("A")
plt.ylabel("B")
plt.show()

plt.figure()
plt.plot(data['A'][:100], data['Result'][:100])
plt.title("Trend of Result")
plt.xlabel("Index")
plt.ylabel("Result")
plt.show()

plt.figure()
times_loop = [time_corr_loop, time_sum_loop, time_sim_loop, time_label_loop, time_mean_loop]
times_fast = [time_corr_fast, time_sum_fast, time_sim_fast, time_label_fast, time_mean_fast]

labels = ['Corr','Sum','Sim','Label','Mean']

x = np.arange(len(labels))

plt.bar(x - 0.2, times_loop, 0.4)
plt.bar(x + 0.2, times_fast, 0.4)
plt.xticks(x, labels)
plt.title("Loop vs Optimized Time Comparison")
plt.xlabel("Operations")
plt.ylabel("Time")
plt.show()