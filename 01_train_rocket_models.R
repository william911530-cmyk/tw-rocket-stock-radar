# 01_train_rocket_models.R：純台股飆股（未來 5 日收盤實漲 >= 7%）三大模型訓練
library(data.table)
library(dplyr)
library(zoo)
library(randomForest)
library(xgboost)

data_dir <- path.expand("~/6.01上課實作/我的小隊/workspace/shared/backtest/data")
out_dir  <- "C:/Users/willi/Desktop/tw_rocket_radar"

dir.create(file.path(out_dir, "models"), recursive = TRUE, showWarnings = FALSE)
source(file.path(out_dir, "feature_rocket.R"))

csv_files <- list.files(data_dir, pattern = "\\.csv$", full.names = TRUE)
print(paste("掃描到", length(csv_files), "個原始 CSV，開始過濾純台股飆股樣本..."))

ROCKET_THRESHOLD <- 0.07   # 飆股定義：未來 5 個交易日收盤實漲 >= 7%
MIN_AVG_VOL      <- 500000 # 流動性門檻：近 20 日均量 >= 500 張
TRAIN_START      <- as.Date("2021-01-01")
SPLIT_DATE       <- as.Date("2026-01-01")

all_list   <- list()
tw_tickers <- c()

for (f in csv_files) {
  ticker <- gsub("\\.csv$", "", basename(f))
  
  # 嚴格只留純台股個股（排除美股與 00 開頭的 ETF/債券）
  if (!grepl("\\.(TW|TWO)$", ticker)) next
  if (grepl("^00", ticker)) next
  
  df <- tryCatch(fread(f, check.names = TRUE, data.table = FALSE), error = function(e) NULL)
  if (is.null(df) || nrow(df) < 100) next
  if (!all(c("Date", "Open", "High", "Low", "Close", "Adj.Close", "Volume") %in% names(df))) next
  
  df$Date <- as.Date(as.character(df$Date))
  df <- df %>%
    filter(!is.na(Date), !is.na(Open), !is.na(High), !is.na(Low),
           !is.na(Close), !is.na(Adj.Close), Adj.Close > 0, High >= Low) %>%
    arrange(Date)
  if (nrow(df) < 100) next
  
  recent_vol <- mean(tail(df$Volume, 20), na.rm = TRUE)
  if (is.na(recent_vol) || recent_vol < MIN_AVG_VOL) next
  
  tw_tickers <- c(tw_tickers, ticker)
  
  # 預留 120 日曆日給 60 日均線與 60 日高低點暖機
  df <- df %>% filter(Date >= (TRAIN_START - 120))
  if (nrow(df) < 80) next
  
  df_feat <- create_rocket_features(df) %>%
    mutate(
      Ticker     = ticker,
      fwd_ret_5d = (lead(Adj.Close, 5) / Adj.Close) - 1,
      Y_rocket   = ifelse(fwd_ret_5d >= ROCKET_THRESHOLD, 1, 0)
    ) %>%
    filter(Date >= TRAIN_START) %>%
    select(Date, Ticker, all_of(ROCKET_FEATURES), fwd_ret_5d, Y_rocket) %>%
    na.omit()
  
  if (nrow(df_feat) > 0) all_list[[ticker]] <- df_feat
}

write.csv(data.frame(Ticker = tw_tickers), file.path(out_dir, "tickers_tw.csv"), row.names = FALSE)

panel <- bind_rows(all_list)
rm(all_list); gc()

train_df <- panel %>% filter(Date < SPLIT_DATE)
test_df  <- panel %>% filter(Date >= SPLIT_DATE)
rm(panel); gc()

base_rate <- mean(test_df$Y_rocket == 1)
print(paste("活躍純台股數：", length(tw_tickers), "檔"))
print(paste0("2026 測試集飆股自然出現率 (Base Rate)：", round(base_rate * 100, 2), "%"))

form_str <- as.formula(paste("Y_rocket ~", paste(ROCKET_FEATURES, collapse = " + ")))

# --- 1. GLM 羅吉斯迴歸 ---
print(">>> [1/3] 訓練飆股 GLM...")
glm_mod <- glm(form_str, data = train_df, family = binomial, model = FALSE, y = FALSE)
glm_prob <- predict(glm_mod, newdata = test_df, type = "response")
glm_mod$residuals <- c(); glm_mod$fitted.values <- c()
glm_mod$effects <- c();   glm_mod$linear.predictors <- c()
glm_mod$weights <- c();   glm_mod$prior.weights <- c()
glm_mod$data <- c();      glm_mod$qr$qr <- c()
saveRDS(glm_mod, file.path(out_dir, "models/rocket_glm.rds"))

# --- 2. Random Forest（針對極度不平衡採用 1:1 分層平衡抽樣）---
print(">>> [2/3] 訓練飆股 Random Forest (分層平衡抽樣)...")
set.seed(2026)
train_rf <- train_df
train_rf$Y_rocket <- factor(train_rf$Y_rocket, levels = c(0, 1))
n_each <- min(15000, sum(train_rf$Y_rocket == "1"))

rf_mod <- randomForest(
  formula  = form_str,
  data     = train_rf,
  ntree    = 200,
  mtry     = 3,
  strata   = train_rf$Y_rocket,
  sampsize = c("0" = n_each, "1" = n_each),
  nodesize = 80,
  maxnodes = 80,
  importance = TRUE
)
rf_prob <- predict(rf_mod, newdata = test_df, type = "prob")[, "1"]
saveRDS(rf_mod, file.path(out_dir, "models/rocket_rf.rds"))
rm(train_rf); gc()

# --- 3. XGBoost（針對稀少飆股事件使用 aucpr 最佳化）---
print(">>> [3/3] 訓練飆股 XGBoost...")
dtrain <- xgb.DMatrix(data = as.matrix(train_df[, ROCKET_FEATURES]), label = train_df$Y_rocket)
dtest  <- xgb.DMatrix(data = as.matrix(test_df[, ROCKET_FEATURES]),  label = test_df$Y_rocket)

set.seed(2026)
xgb_mod <- xgb.train(
  params = list(
    objective        = "binary:logistic",
    eval_metric      = "aucpr",
    max_depth        = 5,
    eta              = 0.05,
    min_child_weight = 25,
    subsample        = 0.8,
    colsample_bytree = 0.8
  ),
  data = dtrain, nrounds = 180, verbose = 0
)
xgb_prob <- predict(xgb_mod, newdata = dtest)
xgb.save(xgb_mod, file.path(out_dir, "models/rocket_xgb.json"))

# --- 飆股專屬 2026 樣本外成績單（看 Top 5% 抓飆股命中率、Lift 倍數與真實平均報酬）---
eval_rocket <- function(name, df_eval, prob) {
  cutoff  <- quantile(prob, 0.95, na.rm = TRUE)
  top_idx <- which(prob >= cutoff)
  
  hit_rate  <- mean(df_eval$Y_rocket[top_idx] == 1)
  lift      <- hit_rate / mean(df_eval$Y_rocket == 1)
  avg_ret5d <- mean(df_eval$fwd_ret_5d[top_idx], na.rm = TRUE)
  mkt_ret5d <- mean(df_eval$fwd_ret_5d, na.rm = TRUE)
  
  data.frame(
    Model             = name,
    Top5pct_HitRate   = paste0(round(hit_rate * 100, 2), "%"),
    Lift_vs_Random    = paste0(round(lift, 2), "x"),
    Top5pct_AvgRet5D  = paste0(round(avg_ret5d * 100, 2), "%"),
    AllStock_AvgRet5D = paste0(round(mkt_ret5d * 100, 2), "%")
  )
}

print("================ 2026 飆股模型樣本外測試成績單 ================")
print(bind_rows(
  eval_rocket("1. Rocket GLM", test_df, glm_prob),
  eval_rocket("2. Rocket RF",  test_df, rf_prob),
  eval_rocket("3. Rocket XGB", test_df, xgb_prob)
), row.names = FALSE)