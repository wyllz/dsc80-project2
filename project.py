# project.py


import pandas as pd
import numpy as np
np.set_printoptions(threshold=20, suppress=True, legacy='1.21')

from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
pd.options.plotting.backend = 'plotly'

from IPython.display import display

# DSC 80 preferred styles
pio.templates["dsc80"] = go.layout.Template(
    layout=dict(
        margin=dict(l=30, r=30, t=30, b=30),
        autosize=True,
        width=600,
        height=400,
        xaxis=dict(showgrid=True),
        yaxis=dict(showgrid=True),
        title=dict(x=0.5, xanchor="center"),
    )
)
pio.templates.default = "simple_white+dsc80"
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------
# QUESTION 1
# ---------------------------------------------------------------------


def clean_loans(loans):

    loans_cleaned = loans.copy()

    loans_cleaned['emp_title'] = loans_cleaned['emp_title'].str.lower().str.strip()

    loans_cleaned['emp_title'] = loans_cleaned['emp_title'].replace('rn', 'registered nurse')

    loans_cleaned['issue_d'] = pd.to_datetime(loans_cleaned['issue_d'])

    loans_cleaned['term'] = loans_cleaned['term'].str.replace(' months', '').astype(int)
    
    loans_cleaned['term_end'] = loans_cleaned.apply(
        lambda row: row['issue_d'] + pd.DateOffset(months=row['term']),
        axis=1
    )

    return loans_cleaned
    


    



# ---------------------------------------------------------------------
# QUESTION 2
# ---------------------------------------------------------------------


def correlations(df, pairs):
    r_col1_col2 = []
    corr_value = []
    for col1, col2 in pairs:
        corr = df[col1].corr(df[col2])
        r_col1_col2.append((f'r_{col1}_{col2}'))
        corr_value.append(corr)
    return pd.Series(corr_value, index=r_col1_col2)
    


# ---------------------------------------------------------------------
# QUESTION 3    
# ---------------------------------------------------------------------


def create_boxplot(loans):
    df = loans.copy()
    df['credit_score_bin'] = pd.cut(df['fico_range_low'],  
                            bins=[580, 670, 740, 800, 850], 
                            right=False, 
                            labels=['[580, 670)', '[670, 740)', '[740, 800)', '[800, 850)'])
    df['credit_score_bin'] = df['credit_score_bin'].astype(str)
    fig = px.box(df, 
             x='credit_score_bin',  
             y='int_rate', 
             color='term',
             color_discrete_map={36: 'purple', 60: 'gold'},  
             title='Interest Rate vs. Credit Score',
             labels={
                 'int_rate': 'Interest Rate (%)', 
                 'credit_score_bin': 'Credit Score Range',
                 'term': 'Loan Length (months)'
             })
    return fig


# ---------------------------------------------------------------------
# QUESTION 4
# ---------------------------------------------------------------------


def ps_test(loans, N):
    loans = loans.copy()
    loans['has_ps'] = loans['desc'].notna()
    
    observed_stat = (
        loans.groupby('has_ps')['int_rate'].mean()[True] - 
        loans.groupby('has_ps')['int_rate'].mean()[False]
    )
    
    stats = []
    for _ in range(N):
        shuffled = loans['has_ps'].sample(frac=1).reset_index(drop=True)
        loans['shuffled'] = shuffled
        stat = (
            loans.groupby('shuffled')['int_rate'].mean()[True] - 
            loans.groupby('shuffled')['int_rate'].mean()[False]
        )
        stats.append(stat)
    
    return np.mean(np.array(stats) >= observed_stat)
    
def missingness_mechanism():
    return 2
    
def other_missingness():
    return 1


# ---------------------------------------------------------------------
# QUESTION 5
# ---------------------------------------------------------------------


def tax_owed(income, brackets):
    total_tax = 0

    for i in range(len(brackets)):
        rate = brackets[i][0]
        lower_limit = brackets[i][1]
        if i < len(brackets) - 1:
            upper_limit = brackets[i+1][1]
        else:
            upper_limit = float('inf')
        
        if income > upper_limit:
            taxable_amount = upper_limit - lower_limit
            total_tax += rate * taxable_amount
        elif income > lower_limit:
            taxable_amount = income - lower_limit
            total_tax += rate * taxable_amount 
            break
        else:
            break

    return total_tax
    


# ---------------------------------------------------------------------
# QUESTION 6
# ---------------------------------------------------------------------


def clean_state_taxes(state_taxes_raw):
    state_taxes_raw = state_taxes_raw.dropna(how='all')

    def state_col(df):
        nonsense = df['State'].str.contains(r'\(', na=False)
        df.loc[nonsense, 'State'] = np.nan
        df['State'] = df['State'].ffill()
        return df

    def rate_col(df):
        df['Rate'] = (
            df['Rate']
            .str.replace('%', '', regex=False)
            .str.strip()
            .str.replace('none', '0', case=False, regex=False)
        )
        df['Rate'] = (df['Rate'].astype(float) / 100).round(2)
        return df

    def lower_limit_col(df):
        df['Lower Limit'] = (
            df['Lower Limit']
            .str.replace(r'[\$,]', '', regex=True)  
            .str.strip()
            .fillna(0)
            .astype(float)
            .astype(int)
        )
        return df

    return state_taxes_raw.pipe(state_col).pipe(rate_col).pipe(lower_limit_col)

   


    


# ---------------------------------------------------------------------
# QUESTION 7
# ---------------------------------------------------------------------


def state_brackets(state_taxes):
    return (
        state_taxes
        .groupby('State')
        .apply(lambda df: list(zip(df['Rate'], df['Lower Limit'])))
        .to_frame(name='bracket_list')
    )

def combine_loans_and_state_taxes(loans, state_taxes):
    import json
    with open(Path('data') / 'state_mapping.json') as f:
        state_mapping = json.load(f)  
    brackets = state_brackets(state_taxes)  

    brackets.index = brackets.index.map(state_mapping)  

    loans = loans.rename(columns={'addr_state': 'State'})
    merged = loans.merge(brackets, left_on='State', right_index=True, how='left')
    return merged


# ---------------------------------------------------------------------
# QUESTION 8
# ---------------------------------------------------------------------


def find_disposable_income(loans_with_state_taxes):
    FEDERAL_BRACKETS = [
        (0.10, 0),
        (0.12, 11000),
        (0.22, 44725),
        (0.24, 95375),
        (0.32, 182100),
        (0.35, 231251),
        (0.37, 578125)
    ]
    
    df = loans_with_state_taxes.copy()
    
    df['federal_tax_owed'] = df['annual_inc'].apply(
        lambda inc: tax_owed(inc, FEDERAL_BRACKETS)
    )
    
    df['state_tax_owed'] = df.apply(
        lambda row: tax_owed(row['annual_inc'], row['bracket_list']),
        axis=1
    )
    
    df['disposable_income'] = (
        df['annual_inc'] - df['federal_tax_owed'] - df['state_tax_owed']
    )
    
    return df


# ---------------------------------------------------------------------
# QUESTION 9
# ---------------------------------------------------------------------


def aggregate_and_combine(loans, keywords, quantitative_column, categorical_column):
    result = {}
    
    for keyword in keywords:
        mask = loans['emp_title'].str.contains(keyword, na=False)
        filtered = loans[mask]
        
        
        per_category = filtered.groupby(categorical_column)[quantitative_column].mean()
        
        
        overall = pd.Series(
            {categorical_column: 'Overall', quantitative_column: filtered[quantitative_column].mean()}
        )
        
        col_name = f'{keyword}_mean_{quantitative_column}'
        result[col_name] = per_category
    
    df = pd.DataFrame(result)
    
    
    overall_row = {}
    for keyword in keywords:
        mask = loans['emp_title'].str.contains(keyword, na=False)
        col_name = f'{keyword}_mean_{quantitative_column}'
        overall_row[col_name] = loans[mask][quantitative_column].mean()
    
    df.loc['Overall'] = overall_row
    df.index.name = categorical_column
    
    return df


# ---------------------------------------------------------------------
# QUESTION 10
# ---------------------------------------------------------------------


def exists_paradox(loans, keywords, quantitative_column, categorical_column):
    df = aggregate_and_combine(loans, keywords, quantitative_column, categorical_column)
    col1, col2 = df.columns
    non_overall = df.iloc[:-1].dropna()
    overall = df.iloc[-1]
    col1_dominates = (non_overall[col1] > non_overall[col2]).all()
    col2_dominates = (non_overall[col2] > non_overall[col1]).all()
    overall_flipped = (overall[col1] < overall[col2]) if col1_dominates else (overall[col1] > overall[col2])
    return bool((col1_dominates or col2_dominates) and overall_flipped)

def paradox_example(loans):
    return {
        'loans': loans,
        'keywords': ['manager', 'driver'],
        'quantitative_column': 'int_rate',
        'categorical_column': 'term'
    }
