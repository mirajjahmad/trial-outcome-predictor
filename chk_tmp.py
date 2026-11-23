from trialpred import db
from trialpred.synonyms import combo_approval_rows
import pandas as pd
c = db.connect()
trials = pd.read_sql("SELECT nct_id, interventions, first_post_date FROM trials", c)
x = combo_approval_rows(c, trials, dated=False)
print(len(x), "rows,", x.drug_key.nunique(), "code keys")
names = dict(c.execute("select application_number, brand_keys from fda_combos").fetchall())
x["brand"] = x.application_number.map(names)
print(x.drop_duplicates("drug_key").sample(25, random_state=2).to_string())
