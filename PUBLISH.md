# Run, review and publish

1. Reproduce the study with the README commands or run the standalone notebook. Inspect the first unanimous error in the figure using image ID 9 in the votes file. Check the ratios against the summary.
2. Record what you personally ran, inspected and changed. Keep the AI assistance disclosure and dataset attribution. For an independent contribution, try a new masking severity or a source-order control. Document the hypothesis before seeing the results.
3. If you run the optional reviewer, check the full raw report. Include the model revision, errors and invalid answers. Keep drafts, credentials, personal information and private application material out of the repository.
4. Create an empty GitHub repository named shared-errors. From the folder containing README.md, run the commands below after substituting your GitHub account. Review the staged files before committing. Publishing is a separate action.

```sh
git init -b main
git add README.md METHODS.md PUBLISH.md .gitignore .github requirements.txt *.py notebooks results tests
git diff --cached --stat
git commit -m "Evaluate shared input errors in five-classifier voting"
git remote add origin https://github.com/YOUR_ACCOUNT/shared-errors.git
git push -u origin main
```

The included action runs unit tests and rebuilds the offline evidence. It does not call a language model. Choose a code license separately if you want others to reuse your code.
