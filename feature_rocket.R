# feature_rocket.R：台股飆股雷達專屬 12 大特徵（量能突襲 + 波動壓縮 + 區間突破）
library(dplyr)
library(zoo)

ROCKET_FEATURES <- c(
  "ret_1d", "ret_5d", "ret_20d",
  "ma5_bias", "ma20_bias", "ma60_bias",
  "ma_squeeze", "vol_ratio_5d", "vol_ratio_20d",
  "vol_squeeze", "pos_60d", "upper_shadow"
)

create_rocket_features <- function(df) {
  df %>%
    arrange(Date) %>%
    mutate(
      # 1. 短中長期動能
      ret_1d  = (Adj.Close / lag(Adj.Close, 1)) - 1,
      ret_5d  = (Adj.Close / lag(Adj.Close, 5)) - 1,
      ret_20d = (Adj.Close / lag(Adj.Close, 20)) - 1,
      
      # 2. 短中長期均線乖離（判斷剛發動還是已漲太遠）
      ma5       = rollmeanr(Adj.Close, 5, fill = NA),
      ma20      = rollmeanr(Adj.Close, 20, fill = NA),
      ma60      = rollmeanr(Adj.Close, 60, fill = NA),
      ma5_bias  = (Adj.Close / ma5) - 1,
      ma20_bias = (Adj.Close / ma20) - 1,
      ma60_bias = (Adj.Close / ma60) - 1,
      
      # 3. 均線糾結度（5/20/60日均線收斂越緊，變盤噴發力道越強）
      ma_max     = pmax(ma5, ma20, ma60),
      ma_min     = pmin(ma5, ma20, ma60),
      ma_squeeze = ifelse(ma20 > 0, (ma_max - ma_min) / ma20, NA),
      
      # 4. 成交量突襲倍數（相對 5 日與 20 日均量突然放大）
      vol_ma5       = rollmeanr(Volume, 5, fill = NA),
      vol_ma20      = rollmeanr(Volume, 20, fill = NA),
      vol_ratio_5d  = ifelse(vol_ma5  > 0, Volume / vol_ma5, NA),
      vol_ratio_20d = ifelse(vol_ma20 > 0, Volume / vol_ma20, NA),
      
      # 5. 波動壓縮比（VCP 概念：近 5 日波動 / 近 20 日波動，數值越小代表盤整越極致）
      sd_5d       = sqrt(pmax(0, rollmeanr(ret_1d^2, 5,  fill = NA) - (rollmeanr(ret_1d, 5,  fill = NA))^2)),
      sd_20d      = sqrt(pmax(0, rollmeanr(ret_1d^2, 20, fill = NA) - (rollmeanr(ret_1d, 20, fill = NA))^2)),
      vol_squeeze = ifelse(sd_20d > 0, sd_5d / sd_20d, NA),
      
      # 6. 近 60 日區間突破位置（1.0 = 創 60 日新高，0.0 = 創 60 日新低）
      high_60d = rollmaxr(High, 60, fill = NA),
      low_60d  = -rollmaxr(-Low, 60, fill = NA),
      pos_60d  = ifelse((high_60d - low_60d) > 0, (Close - low_60d) / (high_60d - low_60d), NA),
      
      # 7. 上影線比率（過高代表高檔遇壓或主力拉高出貨）
      upper_shadow = ifelse(Close > 0, (High - pmax(Open, Close)) / Close, NA)
    ) %>%
    mutate(across(all_of(ROCKET_FEATURES), ~ ifelse(is.finite(.), ., NA)))
}