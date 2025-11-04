# Load necessary packages
library(raster)
library(trend)
library(parallel)
library(doParallel)

# Create output directory for results
output_dir <- "E:/MK_1986_2025/TFPW_MK_1986_2025"
if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
  cat("Created output directory:", output_dir, "\n")
}

# Read multi-band NDMI image
cat("Reading NDMI time series data...\n")
ndmi_stack <- brick("E:/MK_1986_2025/HJMN_ForestNDMI_1986_2025/ndmi_forest_stack_1986_2025.tif")

# Check basic data information
cat("=== NDMI Data Basic Information ===\n")
cat("Number of bands (years):", nlayers(ndmi_stack), "\n")
#cat("Spatial extent:", extent(ndmi_stack), "\n")
cat("Resolution:", res(ndmi_stack), "\n")
cat("Rows x Columns:", nrow(ndmi_stack), "x", ncol(ndmi_stack), "\n")
cat("Total number of pixels:", ncell(ndmi_stack), "\n")

# Define year sequence
years <- 1986:2025
cat("Analysis years:", min(years), "-", max(years), "\n")

# Define TFPW-MK test function
tfpw_mk_test <- function(x, years_vec) {
  # Remove NA values
  if (sum(!is.na(x)) < 10) { # At least 10 valid observations required
    return(c(slope = NA, p_value = NA, statistic = NA, trend = NA))
  }
  
  # Remove missing values
  valid_idx <- which(!is.na(x))
  if (length(valid_idx) < 10) {
    return(c(slope = NA, p_value = NA, statistic = NA, trend = NA))
  }
  
  x_clean <- x[valid_idx]
  years_clean <- years_vec[valid_idx]
  
  tryCatch({
    # 1. Calculate Sen's slope
    sen_slope <- sens.slope(x_clean, conf.level = 0.95)$estimate
    
    # 2. Detrending
    time_seq <- 1:length(x_clean)
    linear_trend <- sen_slope * time_seq
    detrended <- x_clean - linear_trend
    
    # 3. Pre-whitening
    # Check autocorrelation
    acf_result <- acf(detrended, plot = FALSE, lag.max = 1)
    r1 <- acf_result$acf[2] # First-order autocorrelation coefficient
    
    # Only perform pre-whitening if autocorrelation is significant
    if (!is.na(r1) && abs(r1) > 2/sqrt(length(detrended))) {
      # Pre-whitening: Remove autocorrelation from detrended series
      prewhitened <- detrended[-1] - r1 * detrended[-length(detrended)]
      # Add trend back to pre-whitened series
      final_series <- prewhitened + linear_trend[-1]
    } else {
      final_series <- x_clean
    }
    
    # 4. Perform MK test on processed series
    if (length(final_series) >= 10) {
      mk_result <- mk.test(final_series)
      p_value <- mk_result$p.value
      statistic <- mk_result$statistic
      
      # Determine trend direction
      trend_direction <- ifelse(sen_slope > 0, 1, 
                                ifelse(sen_slope < 0, -1, 0))
      
      return(c(slope = sen_slope, 
               p_value = p_value, 
               statistic = statistic,
               trend = trend_direction))
    } else {
      return(c(slope = NA, p_value = NA, statistic = NA, trend = NA))
    }
  }, error = function(e) {
    return(c(slope = NA, p_value = NA, statistic = NA, trend = NA))
  })
}

# Fixed parallel processing function - extract results by position index
process_tfpw_mk_fixed_v2 <- function(ndmi_stack, n_cores = detectCores() - 2) {
  # Convert to matrix for processing
  ndmi_matrix <- getValues(ndmi_stack)
  total_pixels <- nrow(ndmi_matrix)
  
  cat("Total number of pixels:", total_pixels, "\n")
  
  # Set up parallel computing
  cl <- makeCluster(n_cores)
  
  # Correctly export all required variables and functions to parallel environment
  clusterExport(cl, c("years", "tfpw_mk_test"), envir = environment())
  clusterEvalQ(cl, {
    library(trend)
  })
  
  # Parallel TFPW-MK computation
  cat("Starting parallel TFPW-MK test computation...\n")
  
  # Use parLapply instead of parApply for better output control
  results <- parLapply(cl, 1:total_pixels, function(i) {
    tfpw_mk_test(ndmi_matrix[i, ], years)
  })
  
  stopCluster(cl)
  
  # Reorganize results - ensure correct length, extract by position
  slope_vals <- rep(NA, total_pixels)
  pval_vals <- rep(NA, total_pixels)
  stat_vals <- rep(NA, total_pixels)
  trend_vals <- rep(NA, total_pixels)
  
  for (i in 1:total_pixels) {
    if (!is.null(results[[i]]) && !all(is.na(results[[i]]))) {
      # Extract by position index, not by name
      slope_vals[i] <- results[[i]][1]  # First element is slope
      pval_vals[i] <- results[[i]][2]   # Second element is p-value
      stat_vals[i] <- results[[i]][3]   # Third element is statistic
      trend_vals[i] <- results[[i]][4]  # Fourth element is trend direction
    }
  }
  
  return(list(slope = slope_vals, 
              p_value = pval_vals, 
              statistic = stat_vals,
              trend = trend_vals))
}

# Execute TFPW-MK analysis
cat("Starting TFPW-MK analysis...\n")
start_time <- Sys.time()

tfpw_results <- process_tfpw_mk_fixed_v2(ndmi_stack)

end_time <- Sys.time()
cat("TFPW-MK analysis completed, time elapsed:", difftime(end_time, start_time, units = "mins"), "minutes\n")

# Check result lengths
cat("Result length check:\n")
cat("Slope vector length:", length(tfpw_results$slope), "\n")
cat("P-value vector length:", length(tfpw_results$p_value), "\n")
cat("Statistic vector length:", length(tfpw_results$statistic), "\n")
cat("Raster pixel count:", ncell(ndmi_stack), "\n")

# FDR correction
cat("Starting FDR correction...\n")

# Extract p-values and remove NA values
p_values <- tfpw_results$p_value
valid_pixels <- !is.na(p_values)
p_values_valid <- p_values[valid_pixels]

# Perform FDR correction using p.adjust (Benjamini-Hochberg method)
fdr_adjusted <- p.adjust(p_values_valid, method = "fdr")

# Create FDR-corrected p-value vector
p_values_fdr <- rep(NA, length(p_values))
p_values_fdr[valid_pixels] <- fdr_adjusted

# Create result rasters - using setValues
template <- raster(ndmi_stack, 1)  # Use first layer as template

# Sen's slope raster
slope_raster <- setValues(template, tfpw_results$slope)
names(slope_raster) <- "Sen_Slope"

# Z-statistic raster
zstat_raster <- setValues(template, tfpw_results$statistic)
names(zstat_raster) <- "Z_Statistic"

# Original p-value raster
pvalue_raster <- setValues(template, tfpw_results$p_value)
names(pvalue_raster) <- "MK_pvalue"

# FDR-corrected p-value raster
pvalue_fdr_raster <- setValues(template, p_values_fdr)
names(pvalue_fdr_raster) <- "MK_pvalue_FDR"

# Trend direction raster (1: increasing, -1: decreasing, 0: no trend)
trend_raster <- setValues(template, tfpw_results$trend)
names(trend_raster) <- "Trend_Direction"

# Significance raster (based on FDR correction, ¦Á = 0.05)
significance_values <- ifelse(p_values_fdr < 0.05 & !is.na(p_values_fdr), 1, 0)
significance_raster <- setValues(template, significance_values)
names(significance_raster) <- "Significance_FDR_0.05"

# Create trend classification according to Table 1 standards
# Table 1 classification criteria:
# Slope ¡Ý 0.0005 and Z ¡Ý 1.96 -> Significant increase
# Slope ¡Ý 0.0005 and -1.96 < Z < 1.96 -> Non-significant increase
# -0.0005 < Slope < 0.0005 -> Stable
# Slope ¡Ü -0.0005 and -1.96 < Z < 1.96 -> Non-significant decrease
# Slope ¡Ü -0.0005 and Z ¡Ü -1.96 -> Significant decrease

# Trend classification raster
trend_class <- rep(NA, length(tfpw_results$slope))

# Apply classification criteria from Table 1, considering slope, Z-statistic, and p-value
slope_vals <- tfpw_results$slope
zstat_vals <- tfpw_results$statistic
pval_fdr_vals <- p_values_fdr

for (i in 1:length(trend_class)) {
  if (!is.na(slope_vals[i]) & !is.na(zstat_vals[i]) & !is.na(pval_fdr_vals[i])) {
    if (slope_vals[i] >= 0.0005) {
      if (zstat_vals[i] >= 1.96 && pval_fdr_vals[i] < 0.05) {
        trend_class[i] <- 1  # Significant increase
      } else {
        trend_class[i] <- 2  # Non-significant increase
      }
    } else if (slope_vals[i] <= -0.0005) {
      if (zstat_vals[i] <= -1.96 && pval_fdr_vals[i] < 0.05) {
        trend_class[i] <- 5  # Significant decrease
      } else {
        trend_class[i] <- 4  # Non-significant decrease
      }
    } else {
      trend_class[i] <- 3  # Stable
    }
  }
}

trend_class_raster <- setValues(template, trend_class)
names(trend_class_raster) <- "NDMI_Trend_Classification"

# Add classification attributes to trend classification raster
trend_class_raster <- ratify(trend_class_raster)
rat <- levels(trend_class_raster)[[1]]
rat$class <- c("Significant Increase", "Non-significant Increase", "Stable", "Non-significant Decrease", "Significant Decrease")
levels(trend_class_raster) <- rat

# Save results to specified directory
cat("Saving results to:", output_dir, "\n")
writeRaster(slope_raster, file.path(output_dir, "Forest_NDMI_Sen_Slope_TFPW.tif"), overwrite = TRUE)
writeRaster(zstat_raster, file.path(output_dir, "Forest_NDMI_Z_Statistic.tif"), overwrite = TRUE)
writeRaster(pvalue_raster, file.path(output_dir, "Forest_NDMI_MK_pvalue_raw.tif"), overwrite = TRUE)
writeRaster(pvalue_fdr_raster, file.path(output_dir, "Forest_NDMI_MK_pvalue_FDR.tif"), overwrite = TRUE)
writeRaster(trend_raster, file.path(output_dir, "Forest_NDMI_Trend_Direction.tif"), overwrite = TRUE)
writeRaster(significance_raster, file.path(output_dir, "Forest_NDMI_Significance_FDR.tif"), overwrite = TRUE)
writeRaster(trend_class_raster, file.path(output_dir, "Forest_NDMI_Trend_Classification.tif"), overwrite = TRUE)

# Generate statistical summary
cat("\n=== Statistical Analysis Summary ===\n")
total_pixels <- ncell(ndmi_stack)
valid_trend_pixels <- sum(!is.na(tfpw_results$slope))
significant_pixels <- sum(significance_values == 1, na.rm = TRUE)

cat("Total pixels:", total_pixels, "\n")
cat("Valid trend analysis pixels:", valid_trend_pixels, "\n")
cat("Significant pixels after FDR correction:", significant_pixels, "\n")
cat("Proportion of significant pixels:", round(significant_pixels/valid_trend_pixels * 100, 2), "%\n")

# Trend classification statistics
trend_table <- table(trend_class, useNA = "always")
cat("\nTrend classification statistics:\n")
cat("1 - Significant increase:", trend_table[1], "(", round(trend_table[1]/valid_trend_pixels * 100, 2), "%)\n")
cat("2 - Non-significant increase:", trend_table[2], "(", round(trend_table[2]/valid_trend_pixels * 100, 2), "%)\n")
cat("3 - Stable:", trend_table[3], "(", round(trend_table[3]/valid_trend_pixels * 100, 2), "%)\n")
cat("4 - Non-significant decrease:", trend_table[4], "(", round(trend_table[4]/valid_trend_pixels * 100, 2), "%)\n")
cat("5 - Significant decrease:", trend_table[5], "(", round(trend_table[5]/valid_trend_pixels * 100, 2), "%)\n")

# Save statistical results to text file
sink(file.path(output_dir, "TFPW_MK_Analysis_Summary.txt"))
cat("TFPW-MK Trend Analysis Statistical Summary\n")
cat("Generated at:", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\n\n")
cat("Data file: D:/MK/HJMNNNDMIyearMW3.tif\n")
cat("Analysis years: 1986-2021\n")
cat("Total pixels:", total_pixels, "\n")
cat("Valid trend analysis pixels:", valid_trend_pixels, "\n")
cat("Significant pixels after FDR correction:", significant_pixels, "\n")
cat("Proportion of significant pixels:", round(significant_pixels/valid_trend_pixels * 100, 2), "%\n\n")

cat("Trend classification statistics:\n")
cat("1 - Significant increase:", trend_table[1], "(", round(trend_table[1]/valid_trend_pixels * 100, 2), "%)\n")
cat("2 - Non-significant increase:", trend_table[2], "(", round(trend_table[2]/valid_trend_pixels * 100, 2), "%)\n")
cat("3 - Stable:", trend_table[3], "(", round(trend_table[3]/valid_trend_pixels * 100, 2), "%)\n")
cat("4 - Non-significant decrease:", trend_table[4], "(", round(trend_table[4]/valid_trend_pixels * 100, 2), "%)\n")
cat("5 - Significant decrease:", trend_table[5], "(", round(trend_table[5]/valid_trend_pixels * 100, 2), "%)\n")

cat("\nClassification criteria (Table 1):\n")
cat("Significant increase: Slope ¡Ý 0.0005 and Z ¡Ý 1.96 (p < 0.05)\n")
cat("Non-significant increase: Slope ¡Ý 0.0005 and -1.96 < Z < 1.96 (p ¡Ý 0.05)\n")
cat("Stable: -0.0005 < Slope < 0.0005\n")
cat("Non-significant decrease: Slope ¡Ü -0.0005 and -1.96 < Z < 1.96 (p ¡Ý 0.05)\n")
cat("Significant decrease: Slope ¡Ü -0.0005 and Z ¡Ü -1.96 (p < 0.05)\n")

cat("\nFDR correction parameters:\n")
cat("Significance level: ¦Á = 0.05\n")
cat("Correction method: Benjamini-Hochberg (FDR)\n")
cat("Function used: p.adjust(method = 'fdr')\n")
sink()

cat("Analysis completed! All results saved to:", output_dir, "\n")

# Create visualizations
cat("Generating visualization plots...\n")

# Trend classification color scheme
trend_colors <- c("#D73027", "#FDAE61", "#FFFFBF", "#ABD9E9", "#4575B4")
trend_labels <- c("Significant Increase", "Non-significant Increase", "Stable", "Non-significant Decrease", "Significant Decrease")

# Plot trend classification map
png(file.path(output_dir, "NDMI_Trend_Classification_Map.png"), width = 1200, height = 800)
plot(trend_class_raster, 
     col = trend_colors, 
     main = "NDMI Trend Classification (1986-2021)\nTFPW-MK Test + FDR Correction",
     legend = FALSE)
legend("bottomright", legend = trend_labels, fill = trend_colors, cex = 0.8)
dev.off()

# Plot significance map
png(file.path(output_dir, "NDMI_Significance_Map.png"), width = 1200, height = 800)
plot(significance_raster, 
     col = c("gray", "red"),
     main = "NDMI Change Significance (FDR Correction, ¦Á=0.05)\nRed = Significant Change",
     legend = FALSE)
legend("bottomright", legend = c("Non-significant", "Significant"), fill = c("gray", "red"), cex = 0.8)
dev.off()

# Plot Sen's slope map
png(file.path(output_dir, "NDMI_Sen_Slope_Map.png"), width = 1200, height = 800)
plot(slope_raster, 
     main = "NDMI Sen's Slope (1986-2021)\nTFPW-MK Test",
     col = colorRampPalette(c("blue", "white", "red"))(100))
dev.off()

# Plot Z-statistic map
png(file.path(output_dir, "NDMI_Z_Statistic_Map.png"), width = 1200, height = 800)
plot(zstat_raster, 
     main = "NDMI Z-Statistic (1986-2021)\nTFPW-MK Test",
     col = colorRampPalette(c("blue", "white", "red"))(100))
dev.off()

cat("Visualization plots saved to:", output_dir, "\n")