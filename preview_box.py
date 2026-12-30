"""Compatibility entry point for the offline web simulator."""
if __name__ == '__main__':
    from runpy import run_module
    run_module('debug.simulation.preview_box', run_name='__main__')
