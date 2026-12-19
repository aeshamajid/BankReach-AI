from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import pandas as pd
from decision_support import error_cost
from student2_common import TABLES


def main():
    data = pd.read_csv(TABLES / 'student2_nested_comparison.csv')
    rows = []
    for _, row in data.iterrows():
        for cost_fn in (1, 3, 5):
            result = row.to_dict()
            cost = error_cost(row.FP, row.FN, 1, cost_fn)
            result.update(cost_fp=1, cost_fn=cost_fn, total_cost=cost,
                          average_cost=cost/3616, cost_type='hypothetical')
            rows.append(result)
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / 'student2_error_costs.csv', index=False)
    print(result[['model', 'cost_fn', 'total_cost', 'average_cost']].to_string(index=False))


if __name__ == '__main__':
    main()
