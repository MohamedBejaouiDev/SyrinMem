"""
Performance Monitoring Utilities
===============================

Utilities for monitoring system performance and resource usage.
"""

import time
import psutil
import functools
import logging
from typing import Callable, Any

logger = logging.getLogger(__name__)

def monitor_performance(func: Callable) -> Callable:
    """
    Decorator to monitor function performance.

    Args:
        func: Function to monitor

    Returns:
        Wrapped function with performance monitoring
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        # Record start time and memory
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB

        try:
            # Execute function
            result = func(*args, **kwargs)

            # Record end time and memory
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB

            # Calculate metrics
            execution_time = end_time - start_time
            memory_delta = end_memory - start_memory

            # Log performance metrics
            logger.info(f"{func.__name__} performance:")
            logger.info(f"  Execution time: {execution_time:.4f} seconds")
            logger.info(f"  Memory usage: {end_memory:.2f} MB")
            logger.info(f"  Memory delta: {memory_delta:+.2f} MB")

            return result

        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time

            logger.error(f"{func.__name__} failed after {execution_time:.4f} seconds: {str(e)}")
            raise

    return wrapper

class SystemMonitor:
    """System resource monitoring."""

    def __init__(self):
        """Initialize system monitor."""
        self.logger = logging.getLogger(f"{__name__}.SystemMonitor")

    def log_system_status(self):
        """Log current system status."""

        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)

        # Memory usage
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        memory_available = memory.available / 1024 / 1024 / 1024  # GB

        # Disk usage
        disk = psutil.disk_usage('.')
        disk_percent = disk.percent
        disk_free = disk.free / 1024 / 1024 / 1024  # GB

        # Log status
        self.logger.info("System Status:")
        self.logger.info(f"  CPU Usage: {cpu_percent:.1f}%")
        self.logger.info(f"  Memory Usage: {memory_percent:.1f}% ({memory_available:.1f} GB available)")
        self.logger.info(f"  Disk Usage: {disk_percent:.1f}% ({disk_free:.1f} GB free)")

    def check_resource_limits(self) -> bool:
        """
        Check if system resources are within acceptable limits.

        Returns:
            True if resources are acceptable, False otherwise
        """

        # Check CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)
        if cpu_percent > 90:
            self.logger.warning(f"High CPU usage: {cpu_percent:.1f}%")
            return False

        # Check memory usage
        memory = psutil.virtual_memory()
        if memory.percent > 90:
            self.logger.warning(f"High memory usage: {memory.percent:.1f}%")
            return False

        # Check disk space
        disk = psutil.disk_usage('.')
        if disk.percent > 95:
            self.logger.warning(f"Low disk space: {disk.percent:.1f}% used")
            return False

        return True
