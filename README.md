# AI Systems Copilot

AI Systems Copilot is a backend project built with **FastAPI** and **Docker**.  
It provides a modular API foundation for integrating large language models (LLMs) such as OpenAI’s GPT models or other local inference backends.  
The goal of this project is to develop an adaptable backend that can support different AI-based tools and workflows.

---

## Overview

The backend is designed with a clean and scalable structure.  
It uses FastAPI for high-performance APIs, Pydantic for configuration and data validation, and Docker for consistent environment setup.  

Key endpoints include:
- `/health` – to verify service status  
- `/config` – to view active environment configuration  
- `/chat` – a test route for connecting to the LLM layer

---

## Features

- Modular FastAPI application structure (`core`, `api`, `routes`)
- Centralized configuration management with `.env` support  
- Ready for LLM integration (OpenAI or local models)  
- Docker and Docker Compose setup for easy deployment  
- Organized and readable codebase for future expansion

---

## Project Structure

