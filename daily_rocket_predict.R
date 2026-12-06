# daily_rocket_predict.R：台股飆股雷達每日自動掃描（GLM / RF / XGB + 共識總表）
library(quantmod)
library(dplyr)
library(zoo)
library(randomForest)
library(xgboost)

source("feature_rocket.R")
source("tw_official_patch.R")
official_today <- fetch_tw_official_today()
tickers <- read.csv("tickers_tw.csv", stringsAsFactors = FALSE)$Ticker
print(paste("啟動飆股雷達，準備掃描", length(tickers), "檔活躍純台股..."))

glm_mod <- readRDS("models/rocket_glm.rds")
rf_mod  <- readRDS("models/rocket_rf.rds")
xgb_mod <- xgb.load("models/rocket_xgb.json")

# 抓最近 130 日曆日（確保有 >= 65 個交易日算出 60 日均線與高低點）
start_date <- Sys.Date() - 130
rows_list  <- list()

for (tk in tickers) {
  xts_data <- tryCatch({
    suppressWarnings(getSymbols(tk, src = "yahoo", from = start_date, auto.assign = FALSE))
  }, error = function(e) NULL)
  
  if (is.null(xts_data) || nrow(xts_data) < 65) next
  
  df <- data.frame(
    Date      = as.Date(index(xts_data)),
    Open      = as.numeric(Op(xts_data)),
    High      = as.numeric(Hi(xts_data)),
    Low       = as.numeric(Lo(xts_data)),
    Close     = as.numeric(Cl(xts_data)),
    Adj.Close = as.numeric(Ad(xts_data)),
    Volume    = as.numeric(Vo(xts_data))
  ) %>%
    filter(!is.na(Open), !is.na(High), !is.na(Low),
           !is.na(Close), !is.na(Adj.Close), Adj.Close > 0, High >= Low) %>%
    distinct(Date, .keep_all = TRUE) %>%
    arrange(Date)

  df <- append_tw_official(df, tk, official_today)
  
  if (nrow(df) < 65) next
  
  latest_row <- tail(create_rocket_features(df), 1)
  if (any(is.na(latest_row[, ROCKET_FEATURES]))) next
  
  dnew  <- xgb.DMatrix(data = as.matrix(latest_row[, ROCKET_FEATURES, drop = FALSE]))
  p_glm <- round(as.numeric(predict(glm_mod, newdata = latest_row, type = "response")), 4)
  p_rf  <- round(as.numeric(predict(rf_mod,  newdata = latest_row, type = "prob")[, "1"]), 4)
  p_xgb <- round(as.numeric(predict(xgb_mod, newdata = dnew)), 4)
  
  rows_list[[tk]] <- data.frame(
    Ticker        = tk,
    Data_Date     = as.character(latest_row$Date),
    Close         = round(latest_row$Close, 2),
    Volume_Lot    = round(latest_row$Volume / 1000, 1),
    Ret_5D_Pct    = round(latest_row$ret_5d * 100, 2),
    Vol_Ratio_20D = round(latest_row$vol_ratio_20d, 2),
    Pos_60D_Pct   = round(latest_row$pos_60d * 100, 1),
    Prob_GLM      = p_glm,
    Prob_RF       = p_rf,
    Prob_XGB      = p_xgb,
    stringsAsFactors = FALSE
  )
  Sys.sleep(0.05)
}

run_date <- format(Sys.time(), "%Y-%m-%d", tz = "Asia/Taipei")
res_df   <- bind_rows(rows_list)

save_sub <- function(df, prob_col, folder, tag) {
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
  out <- df %>%
    select(Ticker, Data_Date, Close, Volume_Lot, Ret_5D_Pct, Vol_Ratio_20D, Pos_60D_Pct, all_of(prob_col)) %>%
    arrange(desc(.data[[prob_col]])) %>%
    mutate(Rank = row_number()) %>%
    select(Rank, everything())
  
  write.csv(out, file.path(folder, paste0("pred_", tag, "_", run_date, ".csv")), row.names = FALSE)
  write.csv(out, file.path(folder, paste0("LATEST_", tag, ".csv")), row.names = FALSE)
}

if (nrow(res_df) > 0) {
  save_sub(res_df, "Prob_GLM", "outputs/glm", "ROCKET_GLM")
  save_sub(res_df, "Prob_RF",  "outputs/rf",  "ROCKET_RF")
  save_sub(res_df, "Prob_XGB", "outputs/xgb", "ROCKET_XGB")
  
  dir.create("outputs/compare", recursive = TRUE, showWarnings = FALSE)
  cmp <- res_df %>%
    mutate(
      Rank_GLM   = rank(-Prob_GLM, ties.method = "min"),
      Rank_RF    = rank(-Prob_RF,  ties.method = "min"),
      Rank_XGB   = rank(-Prob_XGB, ties.method = "min"),
      Avg_Rank_3 = round((Rank_GLM + Rank_RF + Rank_XGB) / 3, 1)
    ) %>%
    arrange(Avg_Rank_3) %>%
    select(Avg_Rank_3, Ticker, Data_Date, Close, Volume_Lot, Ret_5D_Pct, Vol_Ratio_20D, Pos_60D_Pct,
           Rank_GLM, Rank_RF, Rank_XGB, Prob_GLM, Prob_RF, Prob_XGB)
  
  write.csv(cmp, file.path("outputs/compare", paste0("compare_ROCKET_", run_date, ".csv")), row.names = FALSE)
  write.csv(cmp, "outputs/compare/LATEST_ROCKET_COMPARE.csv", row.names = FALSE)
  print(paste("飆股雷達掃描完成！共", nrow(cmp), "檔，共識前 5 名：", paste(head(cmp$Ticker, 5), collapse = ", ")))
}
