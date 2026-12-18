def pytest_configure(config):
    config.addinivalue_line("markers", "integration: küçük modüller arası uçtan uca zincir")
