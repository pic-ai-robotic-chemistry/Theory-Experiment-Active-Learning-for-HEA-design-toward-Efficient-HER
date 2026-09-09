
import re
from collections import defaultdict

import pandas as pd
from cuspy import ConfigUtils


class TheoResultParser:

    def __init__(self, config):
        self.config = config

    @staticmethod
    def parse_formula(formula: str) -> dict:
        """解析化学式为 {元素: 计数}，支持括号与嵌套。"""
        formula = formula.replace(' ', '')
        token_re = re.compile(r'([A-Z][a-z]?)(\d*)|(\()|(\))(\d*)')
        stack = [defaultdict(int)]  # 栈顶是当前上下文的计数器
        pos = 0

        for m in token_re.finditer(formula):
            # 确保没有未被识别的字符（比如非法符号）
            if m.start() != pos:
                raise ValueError(f'Invalid token at position {pos}: {formula[pos:m.start()]}')
            pos = m.end()

            elem, elem_n, lpar, rpar, rmult = m.groups()

            if elem:  # 元素
                stack[-1][elem] += int(elem_n or 1)
            elif lpar:  # 左括号
                stack.append(defaultdict(int))
            elif rpar:  # 右括号 + 乘数
                if len(stack) == 1:
                    raise ValueError('Unbalanced parentheses: extra closing parenthesis')
                group_counts = stack.pop()
                mult = int(rmult or 1)
                for k, v in group_counts.items():
                    stack[-1][k] += v * mult
            else:
                # 正常不应到达
                raise RuntimeError('Unexpected token state')

        if len(stack) != 1:
            raise ValueError('Unbalanced parentheses: missing closing parenthesis')
        if pos != len(formula):
            raise ValueError(f'Trailing invalid characters: {formula[pos:]}')

        res = dict(stack[0])
        tot_num = sum(res.values())
        # print(f"{tot_num} - {res}")
        return res

    def process(self, idx: int):
        source_df = pd.read_csv(self.config.source_results_for_theo_fp.replace('[ITER]', str(idx)), encoding='utf-8')
        elements_count_and_ratios = {'N_tot': []}
        for el in self.config.elements:
            elements_count_and_ratios[f"N_{el}"] = []
        for _, row in source_df.iterrows():
            formula = str(row['slab'])
            performance = row['rate_limiting_barrier']
            el_and_count = self.parse_formula(formula)
            tot = 0
            for el, c in el_and_count.items():
                elements_count_and_ratios[f"N_{el}"].append(c)
                tot += c
            elements_count_and_ratios['N_tot'].append(tot)

        source_df["N_tot"] = elements_count_and_ratios['N_tot']
        for el in self.config.elements:
            source_df[f"N_{el}"] = elements_count_and_ratios[f"N_{el}"]
            source_df[el] = source_df[f"N_{el}"] / source_df["N_tot"]

        source_df.to_csv(self.config.results_for_theo_fp.replace('[ITER]', str(idx)), encoding='utf-8', index=False)


if __name__ == '__main__':
    conf = ConfigUtils.load_config('../config_v2.json').her_genetic_config
    trp = TheoResultParser(conf)
    trp.process(2)

    # TheoResultParser.parse_formula("Mn14Cr33Fe68Cu88Ir53")
    # TheoResultParser.parse_formula("Mn30Cr32Fe89(Cu11Ir24)3")
    # TheoResultParser.parse_formula("Mn31Cr34Fe89(Cu26Ir25)2")
