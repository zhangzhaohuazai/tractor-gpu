# Contributing to Tractor GPU

Thank you for your interest in contributing to Tractor GPU! This document provides guidelines for contributing to this project.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork: `git clone https://github.com/yourusername/tractor_gpu.git`
3. Create a new branch for your feature or bug fix: `git checkout -b feature-name`
4. Make your changes
5. Test your changes thoroughly
6. Commit your changes with a descriptive commit message
7. Push to your fork: `git push origin feature-name`
8. Submit a pull request

## Code Style

- Follow PEP 8 Python style guidelines
- Use meaningful variable and function names
- Write clear comments and docstrings, especially for complex GPU operations
- Maintain consistency with existing code style

## Development Guidelines

- Ensure your changes work with both CPU and GPU versions where applicable
- Add appropriate error handling for GPU-specific operations
- Update documentation when adding new features
- Write tests for new functionality when possible

## GPU-Specific Considerations

- Handle GPU memory allocation carefully to avoid memory leaks
- Add appropriate fallbacks for systems without CUDA support
- Include proper error handling for CUDA-specific failures
- Ensure proper data transfers between CPU and GPU memory

## Reporting Issues

When reporting issues, please include:
- Your Python version
- Your CUDA version and GPU model
- A minimal example that reproduces the issue
- The expected behavior and actual behavior
- Any relevant error messages

## Pull Request Process

1. Ensure your PR addresses a single issue or adds a single feature
2. Include tests for your changes when applicable
3. Update documentation as needed
4. Make sure all tests pass
5. Your PR will be reviewed and feedback provided

Thank you for contributing to Tractor GPU!