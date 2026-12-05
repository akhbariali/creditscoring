"""Shared Give Me Some Credit field names."""
TARGET = "SeriousDlqin2yrs"
FEATURES = (
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
)
COUNTS = FEATURES[2:3] + FEATURES[5:]
DELINQUENCIES = (FEATURES[2], FEATURES[6], FEATURES[8])
