
import pandas as pd
#The numbers show where medium and High education start in each country

education_levels = {
    'argentina': (5, 9),
    'australia': (2, 3),
    'brazil': (7, 9),
    'canada': (6, 10),
    'france': (4, 10),
    'germany': (3, 5),
    'greece': (5, 9),
    'hungary': (4, 9),
    'india': (5, 9),
    'indonesia': (7, 9),
    'israel': (7, 13),
    'italy': (4, 6),
    'japan': (4, 7),
    'kenya': (6, 11),
    'mexico': (6, 10),
    'netherlands': (5, 8),
    'nigeria': (5, 9),
    'poland': (4, 8),
    'safrica': (7, 15),
    'skorea': (5, 8),
    'spain': (6, 9),
    'sweden': (4, 7),
    'turkey': (7, 9),
    'uk': (3, 7)
}

# Read the original education columns
education_columns = ['d_educ_' + country for country in education_levels]

original = pd.read_csv(
    'Pew Research Center Global Attitudes Spring 2025 Dataset CSV.csv',
    usecols=education_columns
)
df = original.copy()
df['education_harmonised'] = None

#Convert each country's education codes into the same three levels
for country, (medium, high) in education_levels.items():
    column = 'd_educ_' + country
    values = pd.to_numeric(original[column], errors='coerce')



    df.loc[values < medium, 'education_harmonised'] = 'Low'
    df.loc[(values >= medium) & (values < high), 'education_harmonised'] = 'Medium'
    df.loc[(values >= high), 'education_harmonised'] = 'High'

print(df['education_harmonised'].value_counts(dropna=False))
