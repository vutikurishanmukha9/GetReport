export const SAMPLE_DATASETS = {
  sales_retail: {
    filename: "ecommerce_sales_ledger.csv",
    csv: `order_id,customer_name,category,revenue_usd,order_date,customer_tier,shipping_lead_days
1001,Acme Corporation,Electronics,$1250.00,2024-01-15,Enterprise,2
1002,Global Logistics,Office Supplies,$340.50,2024-01-16,Standard,5
1003,Starlight Media,Electronics,$890.00,2024-01-18,Enterprise,1
1004,Apex Health Inc,Services,$2100.00,2024-01-20,VIP,3
1005,Beta Retail,Office Supplies,$150.25,2024-01-21,Standard,4
1006,Nova Systems,Electronics,$4500.00,2024-01-22,Enterprise,2
1007,Horizon Tech,Technology,$980.00,2024-01-25,Standard,
1008,Zenith Media,Services,$620.00,2024-01-28,Standard,6
1009,Omega Goods,Retail,$120.00,2024-02-01,VIP,1
1010,Acme Corporation,Electronics,$1250.00,2024-01-15,Enterprise,2
1011,Pinnacle Labs,Technology,$3100.50,2024-02-04,Enterprise,3
1012,Echo Dynamics,Services,$740.00,2024-02-08,Standard,4
1013,Vanguard Retail,Retail,$430.00,2024-02-10,VIP,2
1014,Solaris Energy,Technology,$5800.00,2024-02-14,Enterprise,1
1015,Crestview Ltd,Office Supplies,$290.00,2024-02-18,Standard,3`
  },
  clinical_vitals: {
    filename: "clinical_trial_vitals.csv",
    csv: `subject_id,age,gender,systolic_bp,diastolic_bp,dosage_mg,adverse_event,cohort
P-101,45,M,128,82,50.0,No,Cohort A
P-102,52,F,135,88,100.0,No,Cohort A
P-103,61,M,142,90,100.0,Yes,Cohort B
P-104,39,F,120,78,50.0,No,Cohort A
P-105,58,M,138,86,100.0,No,Cohort B
P-106,64,F,148,94,150.0,Yes,Cohort B
P-107,41,M,122,80,50.0,No,Cohort A
P-108,70,M,155,98,150.0,Yes,Cohort B
P-109,49,F,130,84,50.0,No,Cohort A
P-110,55,F,136,86,100.0,No,Cohort A
P-111,63,M,144,92,100.0,Yes,Cohort B
P-112,47,F,125,80,50.0,No,Cohort A`
  },
  finance_budget: {
    filename: "quarterly_budget_variance.csv",
    csv: `invoice_id,department,vendor_name,budget_allocated,actual_spend,fiscal_quarter,status
INV-001,Engineering,AWS Cloud,$50000.00,$48200.00,Q1,Approved
INV-002,Marketing,Google Ads,$25000.00,$28500.00,Q1,Over Budget
INV-003,Sales,Salesforce,$15000.00,$15000.00,Q1,Approved
INV-004,HR,Workday,$12000.00,$11800.00,Q1,Approved
INV-005,Engineering,Datadog,$8000.00,$8200.00,Q1,Approved
INV-006,Finance,Stripe,$4000.00,$3900.00,Q1,Approved
INV-007,Marketing,Meta Ads,$18000.00,$22000.00,Q1,Over Budget
INV-008,Operations,WeWork,$30000.00,$30000.00,Q1,Approved
INV-009,Engineering,GitHub Enterprise,$6000.00,$6000.00,Q1,Approved
INV-010,Security,CrowdStrike,$14000.00,$14000.00,Q1,Approved`
  },
  education_perf: {
    filename: "university_academic_cohort.csv",
    csv: `student_id,department,term_gpa,credits_earned,attendance_pct,status
1001,Computer Science,3.82,124,94,Active
1002,Engineering,3.41,118,89,Active
1003,Mathematics,2.65,92,68,Probation
1004,Physics,3.95,128,97,Graduated
1005,Economics,3.12,106,82,Active
1006,Computer Science,3.68,210,91,Graduated
1007,Biology,,84,74,Probation
1008,History,3.25,98,86,Active`
  },
  saas_churn: {
    filename: "saas_retention_telemetry.csv",
    csv: `account_id,account_name,plan_tier,mrr_usd,active_seats,ticket_hours,churn_risk
ACC-01, Acme Systems ,Enterprise,4200,85,12,0.12
ACC-02,Beacon Health,Pro,890,14,54,0.78
ACC-03,Cinder Cloud,Enterprise,6500,120,8,0.06
ACC-04,Delta Ops,Starter,-120,4,62,0.89
ACC-05,Evergreen AI,Pro,1250,22,26,0.31
ACC-06,Falcon Pay,Enterprise,5100,96,15,0.14`
  },
  hr_attrition: {
    filename: "workforce_compensation_attrition.csv",
    csv: `employee_id,department,job_title,salary_band,annual_salary_usd,tenure_months,performance_score
EMP-201,Engineering,Senior Engineer,L5,168000,46,4.7
EMP-202,Engineering,,L4,132000,19,4.1
EMP-203,Sales,Account Executive,L4,118000,28,4.3
EMP-204,Product,Product Manager,L5,154000,52,4.6
EMP-205,Operations,Ops Specialist,L3,79000,11,3.5
EMP-206,Engineering,Staff Engineer,L6,245000,74,4.9`
  }
} satisfies Record<string, { filename: string; csv: string }>;

export type SampleId = keyof typeof SAMPLE_DATASETS;
