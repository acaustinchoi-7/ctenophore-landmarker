# Mnemiopsis leidyi TA morphology: temperature and density experiments
#
# Input:  landmarks.csv  (made by: landmarker.py export ...)
#         design.csv     (which folder is which group; edit this when the design is confirmed)
# Output: results/report.html, results/*.png, results/unit_means.csv, results/model_tables.csv
#
# Run with "Run analysis.bat", or in RStudio: setwd() to this folder and source("analyze.R").

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(nlme)
})

# ---------- settings ----------
USE_UNREVIEWED_AI <- FALSE   # TRUE would let unchecked AI landmarks into the results. Keep FALSE for anything you report.
MIN_LOBE <- 0.05             # LL / BL below this counts as "no lobe" (protocol: no lobe -> landmarks 6 and 7 together)

args <- commandArgs(trailingOnly = FALSE)
f <- sub("^--file=", "", args[grep("^--file=", args)])
here <- if (length(f)) dirname(normalizePath(f)) else getwd()
out <- file.path(here, "results")
dir.create(out, showWarnings = FALSE)

notes <- character()
note <- function(...) notes <<- c(notes, paste0(...))

# ---------- read and filter ----------
lmk <- read.csv(file.path(here, "landmarks.csv"), stringsAsFactors = FALSE, check.names = FALSE)
design <- read.csv(file.path(here, "design.csv"), stringsAsFactors = FALSE, colClasses = "character")

unknown <- setdiff(unique(lmk$folder), design$folder)
if (length(unknown)) note("Not listed in design.csv, so not analysed: ", paste(sort(unknown), collapse = ", "), ".")
excluded <- design %>% filter(tolower(include) != "yes", folder %in% lmk$folder)
for (i in seq_len(nrow(excluded))) note("Excluded in design.csv: ", excluded$folder[i], " (", excluded$note[i], ").")

d <- inner_join(lmk, design, by = "folder") %>% filter(tolower(include) == "yes")
side <- sum(!as.logical(d$sides_ok))
if (side) note(side, " photos dropped because landmarks were placed on the wrong side (check them in ImageJ).")
d <- d %>% filter(as.logical(sides_ok))
ai_skip <- sum(d$source == "AI, not reviewed")
if (!USE_UNREVIEWED_AI && ai_skip) note(ai_skip, " AI-landmarked photos not used yet because nobody has reviewed them (use the review screen).")
if (!USE_UNREVIEWED_AI) d <- d %>% filter(source != "AI, not reviewed")
dup <- d %>% filter(pixel_id != "") %>% group_by(pixel_id) %>% filter(n_distinct(folder) > 1) %>% ungroup()
if (nrow(dup)) {
  note(nrow(dup), " photos dropped because the identical photo appears in more than one included folder: ",
       paste(unique(dup$folder), collapse = ", "), ".")
  d <- d %>% filter(!(pixel_id %in% dup$pixel_id))
}
nodate <- sum(d$date == "")
if (nodate) note(nodate, " photos dropped because no date could be read from the file name.")
d <- d %>% filter(date != "")

# ---------- shape measures (ratios, so they don't depend on zoom or pixel size) ----------
METRICS <- c(
  width_index  = "Width / length (TABW / BL)",
  pharynx      = "Pharynx / length (PL / BL)",
  bulbs        = "Tentacle-bulb spacing / length (TATB / BL)",
  comb_row     = "Landmarks 11-12 / length (AECL / BL)",
  lobe         = "Lobe length / length (LL / BL), lobed animals only",
  lobe_mouth   = "Lobe-to-mouth / length (LTM / BL), lobed animals only"
)
d <- d %>%
  mutate(date = as.Date(date),
         unit = paste(folder, container, sep = " / "),
         has_lobe = LL / BL > MIN_LOBE,
         width_index = TABW / BL, pharynx = PL / BL, bulbs = TATB / BL, comb_row = AECL / BL,
         lobe = ifelse(has_lobe, LL / BL, NA), lobe_mouth = ifelse(has_lobe, LTM / BL, NA),
         group = case_when(experiment == "temperature" ~ paste0(line, " ", temperature),
                           experiment == "density" ~ paste0(line, " N=", density),
                           TRUE ~ line)) %>%
  group_by(experiment) %>% mutate(day = as.numeric(date - min(date))) %>% ungroup()

# one row per container per date (photos of the same container that day are averaged;
# in containers with several animals, the animals are averaged too, because the container is the replicate)
nan2na <- function(x) ifelse(is.nan(x), NA, x)
units <- d %>%
  group_by(experiment, group, line, temperature, density, folder, unit, date, day) %>%
  summarise(photos = n(), BL_px = mean(BL), lobed = mean(has_lobe),
            across(all_of(names(METRICS)), ~ nan2na(mean(.x, na.rm = TRUE))), .groups = "drop")
write.csv(units, file.path(out, "unit_means.csv"), row.names = FALSE)

# ---------- plots and models per experiment ----------
term_words <- function(t) {
  t <- gsub("factor\\(temperature\\)", "temperature", t)
  t <- gsub("factor\\(density\\)", "density", t)
  t <- gsub("^line$", "line", t)
  t <- gsub("^day_c$", "change over time", t)
  t <- gsub("day_c", "time", t)
  t <- gsub(":", " x ", t)
  t
}
fmt_p <- function(p) ifelse(p < 0.001, "< 0.001", sprintf("%.3f", p))
img <- function(file) sprintf('<img src="%s" style="max-width:100%%">', file)
html_table <- function(df) knitr::kable(df, format = "html", row.names = FALSE, table.attr = 'class="t"')

sections <- character()
tables <- list()
for (ex in sort(unique(units$experiment))) {
  u <- units %>% filter(experiment == ex)
  factors <- c("line", if (ex == "temperature") "factor(temperature)", if (ex == "density") "factor(density)")
  usable <- factors[sapply(factors, function(v) {
    col <- gsub("factor\\(|\\)", "", v)
    length(unique(u[[col]][!is.na(u[[col]]) & u[[col]] != ""])) > 1
  })]
  if (ex == "density" && !"factor(density)" %in% usable)
    note("Density can't be tested yet: only one density level has usable landmarks. Place and review the other density folders first.")

  # plots
  long <- do.call(rbind, lapply(names(METRICS), function(m)
    data.frame(group = u$group, day = u$day, metric = METRICS[[m]], value = u[[m]])))
  long <- long[!is.na(long$value), ]
  p <- ggplot(long, aes(day, value, colour = group)) +
    stat_summary(fun = mean, geom = "line", position = position_dodge(0.6)) +
    stat_summary(fun.data = mean_se, geom = "pointrange", position = position_dodge(0.6), size = 0.3) +
    facet_wrap(~ metric, scales = "free_y", ncol = 2, labeller = label_wrap_gen(38)) +
    labs(x = "Days since first photo", y = "Ratio (mean +/- SE across containers)", colour = NULL,
         title = paste("Shape over time:", ex, "experiment")) +
    theme_bw(11) + theme(legend.position = "top")
  ggsave(file.path(out, paste0(ex, "_shape.png")), p, width = 10, height = 9, dpi = 120)

  p2 <- ggplot(u, aes(day, lobed, colour = group)) +
    stat_summary(fun = mean, geom = "line", position = position_dodge(0.6)) +
    stat_summary(fun = mean, geom = "point", position = position_dodge(0.6)) +
    scale_y_continuous(labels = function(x) paste0(round(100 * x), "%"), limits = c(0, 1)) +
    labs(x = "Days since first photo", y = "Photos with lobes", colour = NULL, title = "Share of animals with lobes") +
    theme_bw(11) + theme(legend.position = "top")
  ggsave(file.path(out, paste0(ex, "_lobes.png")), p2, width = 7, height = 4.5, dpi = 120)

  p3 <- ggplot(u, aes(day, BL_px, colour = group)) +
    stat_summary(fun = mean, geom = "line", position = position_dodge(0.6)) +
    stat_summary(fun.data = mean_se, geom = "pointrange", position = position_dodge(0.6), size = 0.3) +
    labs(x = "Days since first photo", y = "Body length (pixels)", colour = NULL,
         title = "Body length in pixels (only comparable if zoom was the same for every photo)") +
    theme_bw(11) + theme(legend.position = "top")
  ggsave(file.path(out, paste0(ex, "_size_pixels.png")), p3, width = 7, height = 4.5, dpi = 120)

  # mixed models: container measured repeatedly over time -> random intercept per container.
  # Sum coding + centred time make each main effect an average over the other factors and the whole time span.
  options(contrasts = c("contr.sum", "contr.poly"))
  u$day_c <- u$day - mean(u$day)
  rhs <- paste(c(usable, "day_c"), collapse = " * ")
  found <- character()
  rows <- list()
  for (m in names(METRICS)) {
    dm <- u[!is.na(u[[m]]), ]
    if (nrow(dm) < 12 || length(unique(dm$unit)) < 4) {
      note(METRICS[[m]], " not modelled in the ", ex, " experiment: only ", length(unique(dm$unit)), " containers have it.")
      next
    }
    fit <- tryCatch(lme(as.formula(paste(m, "~", rhs)), random = ~ 1 | unit, data = dm, method = "REML",
                        control = lmeControl(opt = "optim")), error = function(e) NULL)
    if (is.null(fit)) {
      empty <- setdiff(unique(u$group), unique(dm$group))
      note("Couldn't model ", METRICS[[m]], " in the ", ex, " experiment",
           if (length(empty)) paste0(": no data at all for ", paste(empty, collapse = ", "), " (see the lobe plot)") else "", ".")
      next
    }
    a <- as.data.frame(anova(fit, type = "marginal"))
    a <- a[rownames(a) != "(Intercept)", ]
    rows[[m]] <- data.frame(experiment = ex, measure = METRICS[[m]], effect = term_words(rownames(a)),
                            F = round(a[["F-value"]], 2), df = paste(a$numDF, a$denDF, sep = ", "),
                            p = fmt_p(a[["p-value"]]), p_raw = a[["p-value"]])
    sig <- rownames(a)[a[["p-value"]] < 0.05]
    if (length(sig)) found <- c(found, sprintf("<li><b>%s</b>: %s</li>", METRICS[[m]],
      paste(sprintf("%s (p %s)", term_words(sig), fmt_p(a[sig, "p-value"])), collapse = "; ")))
  }
  tab <- do.call(rbind, rows)
  tables[[ex]] <- tab
  counts <- u %>% group_by(group) %>% summarise(containers = n_distinct(unit), dates = n_distinct(date), rows = n(), .groups = "drop")

  sections <- c(sections, sprintf("<h2>%s experiment</h2>", tools::toTitleCase(ex)),
    "<h3>Data used</h3>", html_table(counts),
    "<h3>Effects with p &lt; 0.05</h3>",
    if (length(found)) paste0("<ul>", paste(found, collapse = ""), "</ul>") else "<p>None.</p>",
    "<p class='small'>Model for each measure: measure ~ ", rhs,
    ", with a random intercept for each container (each container is photographed on several dates). ",
    "\"x\" means an interaction: the effect of one factor depends on another, for example the temperature effect changing over time.</p>",
    img(paste0(ex, "_shape.png")), img(paste0(ex, "_lobes.png")), img(paste0(ex, "_size_pixels.png")),
    "<h3>Full model table</h3>",
    if (!is.null(tab)) html_table(tab[, c("measure", "effect", "F", "df", "p")]) else "<p>Not enough data for models.</p>")
}
if (length(tables)) write.csv(do.call(rbind, tables), file.path(out, "model_tables.csv"), row.names = FALSE)

src <- d %>% count(folder, source, name = "photos")
html <- c("<!doctype html><html><head><meta charset='utf-8'><title>Mnemiopsis morphology results</title><style>",
  "body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222;line-height:1.45}",
  "table.t{border-collapse:collapse;margin:8px 0 16px}table.t td,table.t th{border:1px solid #ccc;padding:3px 8px;font-size:13px}",
  ".small{font-size:13px;color:#555}.warn{background:#fff6dd;border-left:4px solid #e0a800;padding:8px 12px}</style></head><body>",
  "<h1>Mnemiopsis leidyi TA morphology</h1>",
  sprintf("<p class='small'>Made %s from %d photos (%d container-date averages).</p>", format(Sys.time(), "%Y-%m-%d %H:%M"), nrow(d), nrow(units)),
  "<div class='warn'><b>Read before using these numbers.</b><ul>",
  "<li>The group labels come from folder names in design.csv and are guesses until confirmed.</li>",
  "<li>Shape is measured as ratios to body length, so zoom doesn't matter. Sizes in pixels only compare if every photo used the same zoom.</li>",
  "<li>Six measures are tested, so a few p &lt; 0.05 results can appear by chance. Treat this as exploratory and check the plan with Dr. Edgar.</li></ul></div>",
  if (length(notes)) paste0("<h2>Data notes</h2><ul>", paste0("<li>", notes, "</li>", collapse = ""), "</ul>"),
  sections,
  "<h2>Photos used, by folder</h2>", html_table(src),
  "</body></html>")
writeLines(html, file.path(out, "report.html"), useBytes = TRUE)
cat("Report written to", file.path(out, "report.html"), "\n")
for (n in notes) cat("-", n, "\n")
