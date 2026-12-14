args <- commandArgs(trailingOnly = TRUE)
if (length(args) && !identical(args, '--all')) stop('Usage: install_R_packages.R [--all]')
versions <- c(pROC = '1.19.0.1', logistf = '1.26.1')
targets <- data.frame(package = names(versions), version = unname(versions))
matches <- function(package, version) {
  requireNamespace(package, quietly = TRUE) && packageVersion(package) == package_version(version)
}
needed <- !mapply(matches, targets$package, targets$version)
if (any(needed)) {
  if (!requireNamespace('remotes', quietly = TRUE)) {
    install.packages('remotes', repos = 'https://cloud.r-project.org')
  }
  for (i in which(needed)) {
    remotes::install_version(targets$package[[i]], version = targets$version[[i]],
      repos = 'https://cloud.r-project.org', upgrade = 'never', dependencies = NA)
  }
}
if (!all(mapply(matches, targets$package, targets$version))) stop('R package versions differ from the tested environment.')
print(targets, row.names = FALSE)
