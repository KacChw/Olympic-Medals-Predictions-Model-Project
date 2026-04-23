import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Ładowanie danych
# Zakładamy, że plik nazywa się 'athletes.csv'
df = pd.read_csv('athlete_events.csv')

# 2. Przygotowanie danych (Preprocessing)
# Musimy zamienić kolumnę Medal na wartość numeryczną, aby liczyć korelacje
# NA = 0, Bronze/Silver/Gold = 1
df['Medal_Won'] = df['Medal'].apply(lambda x: 1 if pd.notnull(x) and x != 'NA' else 0)

# Usuwamy wiersze z brakującymi danymi o wzroście/wadze do analizy korelacji
df_clean = df.dropna(subset=['Age', 'Height', 'Weight'])

# 3. Analiza korelacji numerycznych
print("Macierz korelacji cech fizycznych z medalami:")
correlation = df_clean[['Age', 'Height', 'Weight', 'Medal_Won']].corr()
print(correlation['Medal_Won'].sort_values(ascending=False))

# 4. Wizualizacja korelacji
plt.figure(figsize=(10, 8))
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Korelacja cech sportowca ze zdobyciem medalu")
plt.savefig('correlation_heatmap.png')

# 5. Kto ma największe szanse? (Analiza grupowa)
# Sprawdzamy średnią zdobywalność medali wg sportu i wieku
top_sports = df.groupby('Sport')['Medal_Won'].mean().sort_values(ascending=False).head(10)
print("\nSporty z najwyższym współczynnikiem medalowym:")
print(top_sports)

# 6. Identyfikacja "Weteranów" (Doświadczenie jako klucz)
# Liczymy ile razy dany zawodnik brał udział w igrzyskach
df['Experience'] = df.groupby('Name')['Year'].transform('count')

# Korelacja doświadczenia z medalami
exp_corr = df[['Experience', 'Medal_Won']].corr().iloc[0,1]
print(f"\nKorelacja doświadczenia (liczba startów) z medalami: {exp_corr:.4f}")

# 7. Wytypowanie faworytów
# Szukamy zawodników, którzy:
# - Mają już medale na koncie
# - Startowali więcej niż raz
# - Są w "złotym wieku" dla swojej dyscypliny (np. 23-28 lat)
prospects = df[(df['Experience'] > 1) & (df['Age'] >= 22) & (df['Age'] <= 30)]
top_prospects = prospects.groupby('Name').agg({
    'Medal_Won': 'sum',
    'Experience': 'first',
    'Sport': 'first'
}).sort_values(by='Medal_Won', ascending=False).head(10)

print("\nZawodnicy z największymi szansami (historyczni liderzy w bazie):")
print(top_prospects)