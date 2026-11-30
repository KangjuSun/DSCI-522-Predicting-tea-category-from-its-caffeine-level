"""Download a CSV file from the web and extract it.

Writes the CSV file to a folder of raw data.
"""

from pathlib import Path

import click
import requests


@click.command()
@click.option(
    "--url", type=str, required=True, help="URL of the zip archive to download."
)
@click.option(
    "--write-to",
    type=click.Path(file_okay=False),
    required=True,
    help="Folder to save the raw data in (created if it doesn't exist).",
)
def main(url, write_to):
    """Download the CSV at URL to a specified path.

    Parameters
    ----------
    url : str
        URL of the CSV file to download.
    write_to : str
        Folder to save the file in, e.g. ``data/raw``. Created if it
        does not exist. The file keeps the name from the end of the URL.

    Returns
    -------
    None
        The file is written to ``write_to``. If it already exists there,
        nothing is downloaded.

    Raises
    ------
    requests.HTTPError
        If the server returns an error status (e.g. 404).

    Examples
    --------
    From the command line:

    $ python download_data.py --url https://chinatea.house/data/chinese-tea-dataset.csv --write_to data/raw
    """
    write_to = Path(write_to)

    # create the folder if it doesn't exist (git does not track empty folders)
    write_to.mkdir(parents=True, exist_ok=True)

    data_path = write_to / Path(url).name

    # download the data if we don't already have a copy
    if data_path.exists():
        click.echo(f"Already downloaded: {data_path}")
        return

    response = requests.get(url, timeout=60)
    response.raise_for_status()
    data_path.write_bytes(response.content)

    click.echo(f"Saved {data_path}")


if __name__ == "__main__":
    main()